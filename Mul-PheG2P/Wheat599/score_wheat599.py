import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def scalar_fusion(x, y, fold_dir, splits, seed):
    from models import MetaTraitFusion, SNPEncoderCNN

    torch.manual_seed(seed)
    predictors = []
    for trait in ("ENV2", "ENV3", "ENV4"):
        # These locally generated checkpoints also contain NumPy fold indices.
        checkpoint = torch.load(fold_dir / f"pretrain_{trait}.pth", map_location="cpu", weights_only=False)
        assert np.array_equal(checkpoint["train_idx"], splits["train"])
        assert np.array_equal(checkpoint["val_idx"], splits["val"])
        encoder = SNPEncoderCNN(**checkpoint["config"]).eval()
        head = nn.Linear(checkpoint["config"]["hidden_dim"], 1).eval()
        encoder.load_state_dict(checkpoint["model_state_dict"])
        head.load_state_dict(checkpoint["head_state_dict"])
        with torch.inference_mode():
            predictions = [head(encoder(batch)).flatten() for batch in x.split(64)]
        predictors.append(torch.cat(predictions))

    features = torch.stack(predictors, dim=1)
    model = MetaTraitFusion(num_traits=features.shape[1], hidden_dim=128)
    train, val, test = (splits[part] for part in ("train", "val", "test"))
    batches = DataLoader(TensorDataset(features[train], y[train]), batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = nn.MSELoss()
    best_loss = float("inf")
    for _ in range(200):
        model.train()
        for batch_x, batch_y in batches:
            optimizer.zero_grad()
            loss(model(batch_x)[0], batch_y).backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_loss = loss(model(features[val])[0], y[val]).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        prediction, _ = model(features[test])
    return prediction.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("author_code", type=Path)
    parser.add_argument("deliverables", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.author_code.resolve()))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    x = torch.from_numpy(np.load(args.results / "inputs" / "wheat599_genotype.npy"))
    y = torch.tensor(pd.read_csv(args.results / "inputs" / "wheat599_phenotype.csv")["ENV1"].to_numpy(), dtype=torch.float32)
    all_test = []
    metrics = []
    predictions = []
    assignments = []

    for fold in range(1, 6):
        fold_dir = args.results / f"fold_{fold}"
        splits = {part: np.load(args.results / f"fold_{fold}_{part}_idx.npy") for part in ("train", "val", "test")}
        combined = np.concatenate(list(splits.values()))
        assert len(combined) == len(x) and np.array_equal(np.sort(combined), np.arange(len(x)))
        for part, rows in splits.items():
            assignments.extend((fold, int(row) + 1, part) for row in rows)
        test = splits["test"]
        all_test.extend(test)
        for method, file, columns in (
            ("Direct CNN", "direct_res.csv", ("Pearson", "MAE", "RMSE")),
            ("Fine-tuned CNN", "fine_tuned_res.csv", ("Pearson", "MAE", "RMSE")),
            ("Repository embedding fusion", "fusion_val_best.csv", ("test_pearson_cal", "test_mae_cal", "test_rmse_cal")),
        ):
            row = pd.read_csv(fold_dir / file).iloc[0]
            metrics.append((fold, method, len(test), *(float(row[col]) for col in columns)))

        estimate = scalar_fusion(x, y, fold_dir, splits, seed=42 + fold)
        observed = y[test].numpy()
        errors = estimate - observed
        metrics.append((fold, "Paper-style prediction fusion", len(test), float(pearsonr(estimate, observed).statistic), float(np.abs(errors).mean()), float(np.sqrt(np.mean(errors ** 2)))))
        predictions.append(pd.DataFrame({"fold": fold, "sample_row": test + 1, "ENV1_observed": observed, "ENV1_predicted": estimate}))
        print(f"Scored fold {fold}", flush=True)

    assert np.array_equal(np.sort(all_test), np.arange(len(x)))
    frame = pd.DataFrame(metrics, columns=["fold", "method", "n_test", "PCC", "MAE", "RMSE"])
    assert np.isfinite(frame[["PCC", "MAE", "RMSE"]].to_numpy()).all()
    args.deliverables.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.deliverables / "wheat599_env1_folds.csv", index=False)
    pd.concat(predictions, ignore_index=True).sort_values("sample_row").to_csv(args.deliverables / "wheat599_env1_predictions.csv", index=False)
    pd.DataFrame(assignments, columns=["fold", "sample_row", "partition"]).to_csv(args.deliverables / "wheat599_split_assignments.csv", index=False)
    grouped = frame.groupby("method", sort=False)[["PCC", "MAE", "RMSE"]]
    summary = grouped.mean().join(grouped.sem(), rsuffix="_SE")
    summary.to_csv(args.deliverables / "wheat599_env1_summary.csv")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
