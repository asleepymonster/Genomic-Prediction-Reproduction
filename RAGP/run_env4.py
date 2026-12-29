import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REPOSITORY_COMMIT = "85675b1e8054fe3e91fdb3e974150f1dde81eee3"
SOURCE_FILES = {
    "wheat599_X.pkl.csv": (
        "example-data/wheat599/SNP_origin/wheat599_X.pkl.csv",
        "951211dcd514a342b4d806f02560192fe2514472",
    ),
    "wheat4.Y": (
        "example-data/wheat599/SNP_origin/wheat4.Y",
        "e931f92b57ed7b4acc98757dabb60a001e234f37",
    ),
    "config_wheat599.json": (
        "RAGP/config/config_wheat599.json",
        "0a38bc899253c22c80bfd15a4623568ca5898d05",
    ),
}
TASK_INDEX = "3"
TOP_K = 5
TEMPERATURE = 1.0
NEGATIVE_WEIGHT = 1.0
PCA_VARIANCE = 0.95
PAPER_PCC = 0.7482


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, features):
        return features + self.layers(features)


class RAGP(nn.Module):
    def __init__(self, input_size, hidden_size, blocks, dropout, beta,
                 k=TOP_K, temperature=TEMPERATURE):
        super().__init__()
        self.beta = beta
        self.k = k
        self.temperature = temperature
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.regressor = nn.Sequential(
            *(ResidualBlock(hidden_size + 1, dropout) for _ in range(blocks)),
            nn.Linear(hidden_size + 1, 1),
        )

    def forward(self, query_x, reference_x, reference_y, exclude_reference=None):
        queries = self.encoder(query_x)
        with torch.no_grad():
            references = self.encoder(reference_x)
            normalized_references = F.normalize(references, dim=1)
        similarity = F.normalize(queries, dim=1) @ normalized_references.T
        if exclude_reference is not None:
            self_match = F.one_hot(exclude_reference, num_classes=len(reference_x)).bool()
            similarity = similarity.masked_fill(self_match, -torch.inf)
        scores, neighbors = torch.topk(similarity, self.k, dim=1)
        weights = torch.softmax(scores / self.temperature, dim=1)
        neighbor_embedding = (weights.unsqueeze(-1) * references[neighbors]).sum(dim=1)
        neighbor_phenotype = (weights * reference_y[neighbors]).sum(dim=1, keepdim=True)
        fused = self.beta * queries + (1.0 - self.beta) * neighbor_embedding
        output = self.regressor(torch.cat((fused, neighbor_phenotype), dim=1)).squeeze(1)
        return output, queries, neighbors, weights


def pearson_loss(prediction, target):
    centered_prediction = prediction - prediction.mean()
    centered_target = target - target.mean()
    covariance = (centered_prediction * centered_target).mean()
    # Match the repository's population covariance and sample standard deviations.
    denominator = prediction.std(correction=1) * target.std(correction=1)
    return 1.0 - covariance / denominator.clamp_min(torch.finfo(prediction.dtype).eps)


def contrastive_loss(embeddings, phenotype, k=TOP_K, negative_weight=NEGATIVE_WEIGHT):
    if len(phenotype) < 2 * k + 1:
        raise ValueError("Training batch is too small for non-overlapping positive and negative pairs.")
    differences = torch.abs(phenotype[:, None] - phenotype[None, :])
    differences.fill_diagonal_(torch.inf)
    ranked = torch.argsort(differences, dim=1, stable=True)
    positive = ranked[:, :k]
    negative = ranked[:, -(k + 1):-1]
    normalized = F.normalize(embeddings, dim=1)
    similarity = normalized @ normalized.T
    mean_positive = similarity.gather(1, positive).mean()
    mean_negative = similarity.gather(1, negative).mean()
    return negative_weight * mean_negative - mean_positive


def load_inputs(data_dir):
    manifest = {}
    for name, (remote_path, expected_blob) in SOURCE_FILES.items():
        data = (data_dir / name).read_bytes()
        git_header = f"blob {len(data)}\0".encode("ascii")
        blob = hashlib.sha1(git_header + data).hexdigest()
        if blob != expected_blob:
            raise ValueError(f"Unexpected file version for {name}: {blob}")
        manifest[name] = {
            "repository_path": remote_path,
            "git_blob_sha1": blob,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    config = json.loads((data_dir / "config_wheat599.json").read_text(encoding="utf-8"))
    markers = pd.read_csv(data_dir / "wheat599_X.pkl.csv", index_col=0)
    phenotype = pd.read_csv(data_dir / "wheat4.Y")
    features = markers.to_numpy(dtype=np.float64)
    labels = phenotype["env4"].to_numpy(dtype=np.float32)
    if features.shape != (599, 1279) or labels.shape != (599,):
        raise ValueError("Expected 599 aligned samples and 1279 genotype markers.")
    if not np.array_equal(markers.index.to_numpy(), np.arange(len(labels))):
        raise ValueError("The genotype row IDs are discontinuous or out of order.")
    if not np.isin(features, [0, 1]).all() or not np.isfinite(labels).all():
        raise ValueError("Unexpected marker values or missing phenotype values.")
    return features, labels, config, manifest


def setup_split(features, config, threads):
    rows = np.arange(len(features))
    train_rows, test_rows = train_test_split(
        rows, test_size=0.2, random_state=config["seeds"]["task_seeds"][TASK_INDEX]
    )
    assert len(train_rows) == 479 and len(test_rows) == 120
    assert not np.intersect1d(train_rows, test_rows).size
    with threadpool_limits(limits=threads, user_api="blas"):
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(features[train_rows])
        pca = PCA(n_components=PCA_VARIANCE, svd_solver="full")
        train_x = pca.fit_transform(scaled_train).astype(np.float32)
        test_x = pca.transform(scaler.transform(features[test_rows])).astype(np.float32)
    return train_rows, test_rows, train_x, test_x, scaler, pca


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def train_epoch(model, reference_x, reference_y, batches, optimizer, auxiliary_weight,
                negative_weight, device):
    model.train()
    losses = torch.zeros(3, device=device)
    for query_x, query_y, position in batches:
        query_x, query_y, position = query_x.to(device), query_y.to(device), position.to(device)
        optimizer.zero_grad()
        prediction, embedding, neighbors, _ = model(query_x, reference_x, reference_y, position)
        if (neighbors == position[:, None]).any().item():
            raise RuntimeError("Training retrieval included the query itself.")
        regression = pearson_loss(prediction, query_y)
        contrastive = contrastive_loss(embedding, query_y, model.k, negative_weight)
        objective = regression + auxiliary_weight * contrastive
        if not torch.isfinite(objective).item():
            raise FloatingPointError("Nonfinite training loss.")
        objective.backward()
        optimizer.step()
        losses += torch.stack((objective, regression, contrastive)).detach() * len(position)
    return (losses / len(reference_x)).tolist()


def fit(model, reference_x, reference_y, config, auxiliary_weight, device):
    training = config["training"]
    all_positions = torch.arange(len(reference_x))
    batches = DataLoader(
        TensorDataset(reference_x.cpu(), reference_y.cpu(), all_positions),
        batch_size=training["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=training["gamma"])
    log = []
    for epoch in range(1, training["epochs"] + 1):
        start = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        objective, regression, contrastive = train_epoch(
            model, reference_x, reference_y, batches, optimizer, auxiliary_weight, NEGATIVE_WEIGHT, device
        )
        scheduler.step()
        duration = time.perf_counter() - start
        log.append((epoch, learning_rate, objective, regression, contrastive, duration))
        print(f"Epoch {epoch:02d}/{training['epochs']} | training loss {objective:.6f} | {duration:.2f} s", flush=True)
    return log


def evaluate(model, reference_x, reference_y, test_x, test_y, train_rows, test_rows, output):
    model.eval()
    with torch.no_grad():
        predictions, _, reference_positions, attention = model(test_x, reference_x, reference_y)
    predictions = predictions.cpu().numpy()
    neighbor_rows = train_rows[reference_positions.cpu().numpy()]
    weights = attention.cpu().numpy()
    if not np.isfinite(predictions).all() or np.isclose(np.std(predictions), 0.0):
        raise RuntimeError("Test predictions are nonfinite or constant.")
    if not np.isin(neighbor_rows, train_rows).all() or np.isin(neighbor_rows, test_rows).any():
        raise RuntimeError("Test retrieval included a sample outside the training reference pool.")
    if not np.allclose(weights.sum(axis=1), 1.0):
        raise RuntimeError("Neighbor weights do not sum to one.")
    write_csv(output / "predictions.csv", ("sample_row_0based", "observed_env4", "prediction"),
              zip(test_rows, test_y, predictions))
    write_csv(
        output / "test_neighbors.csv",
        ("sample_row_0based", "rank", "reference_row_0based", "weight"),
        ((query, rank, ref, weight) for query, rows, values in zip(test_rows, neighbor_rows, weights)
         for rank, (ref, weight) in enumerate(zip(rows, values), start=1)),
    )
    return float(pearsonr(test_y, predictions).statistic)


def main():
    parser = argparse.ArgumentParser(description="Train the full RAGP model on Wheat599 Env4.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device = torch.device(args.device)
    features, labels, config, input_manifest = load_inputs(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(config["seeds"]["main_seed"])
    np.random.seed(config["seeds"]["task_seeds"][TASK_INDEX])

    preprocessing_start = time.perf_counter()
    train_rows, test_rows, train_x, test_x, scaler, pca = setup_split(features, config, args.threads)
    preprocessing_seconds = time.perf_counter() - preprocessing_start
    reference_x = torch.from_numpy(train_x).to(device)
    reference_y = torch.from_numpy(labels[train_rows]).to(device)
    model_config = config["model"]
    hidden_size = model_config["hidden_dim"][TASK_INDEX]
    model = RAGP(train_x.shape[1], hidden_size, model_config["n_blocks"],
                 model_config["dropout_rate"], config["fusion_alpha"]).to(device)
    auxiliary_weight = 0.1 * config["loss_alpha"][TASK_INDEX]

    print(f"Wheat599 Env4 | device {device} | {len(train_rows)} training / {len(test_rows)} testing | PCA {train_x.shape[1]} dimensions", flush=True)
    write_csv(args.output_dir / "split_indices.csv", ("split", "position", "sample_row_0based"),
              ((split, position, row) for split, rows in (("train", train_rows), ("test", test_rows))
               for position, row in enumerate(rows)))
    np.savez_compressed(args.output_dir / "preprocessing.npz", scaler_mean=scaler.mean_,
                        scaler_scale=scaler.scale_, pca_mean=pca.mean_, pca_components=pca.components_,
                        train_rows=train_rows, test_rows=test_rows)

    training_start = time.perf_counter()
    log = fit(model, reference_x, reference_y, config, auxiliary_weight, device)
    training_seconds = time.perf_counter() - training_start
    write_csv(args.output_dir / "training_log.csv",
              ("epoch", "learning_rate", "training_loss", "pearson_loss", "contrastive_loss", "seconds"), log)
    torch.save(model.state_dict(), args.output_dir / "model_epoch15.pt")

    evaluation_start = time.perf_counter()
    score = evaluate(model, reference_x, reference_y, torch.from_numpy(test_x).to(device),
                     labels[test_rows], train_rows, test_rows, args.output_dir)
    evaluation_seconds = time.perf_counter() - evaluation_start
    metrics = {
        "experiment": "Wheat599 Env4 full RAGP",
        "test_pearson_r": score,
        "paper_pearson_r": PAPER_PCC,
        "difference_from_paper": score - PAPER_PCC,
        "test_evaluation_epoch": config["training"]["epochs"],
        "test_evaluation_count": 1,
        "early_stopping": False,
        "validation_set": False,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "marker_count": features.shape[1],
        "marker_encoding": "binary DArT, 0/1",
        "pca_fit_samples": "training only",
        "pca_dimensions": train_x.shape[1],
        "pca_variance_threshold": PCA_VARIANCE,
        "pca_variance_explained": float(pca.explained_variance_ratio_.sum()),
        "hidden_dimension": hidden_size,
        "split_seed": config["seeds"]["task_seeds"][TASK_INDEX],
        "torch_seed": config["seeds"]["main_seed"],
        "learning_rate": config["training"]["learning_rate"],
        "lr_exponential_gamma": config["training"]["gamma"],
        "batch_size": config["training"]["batch_size"],
        "beta": model.beta,
        "contrastive_weight": auxiliary_weight,
        "contrastive_negative_weight": NEGATIVE_WEIGHT,
        "temperature": TEMPERATURE,
        "retrieval_k": TOP_K,
        "positive_pairs_per_query": TOP_K,
        "negative_pairs_per_query": TOP_K,
        "device": str(device),
        "gpu_count": int(device.type == "cuda"),
        "threads": torch.get_num_threads(),
        "preprocessing_seconds": preprocessing_seconds,
        "training_seconds": training_seconds,
        "evaluation_seconds_including_csv_export": evaluation_seconds,
        "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "data_source": {"repository": "https://github.com/l00907l/RAGP", "commit": REPOSITORY_COMMIT,
                        "inputs": input_manifest},
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Test PCC at epoch {config['training']['epochs']}: {score:.6f}", flush=True)


if __name__ == "__main__":
    main()
