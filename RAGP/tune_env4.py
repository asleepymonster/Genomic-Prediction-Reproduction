import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import optuna
import scipy
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from run_env4 import (
    NEGATIVE_WEIGHT, PAPER_PCC, PCA_VARIANCE, REPOSITORY_COMMIT, TASK_INDEX,
    TEMPERATURE, TOP_K, RAGP, evaluate, load_inputs, train_epoch, write_csv,
)


SEED = 3407
VALIDATION_SPLIT_SEED = 2026
TRIALS = 100
STARTUP_TRIALS = 20
MIN_EPOCHS = 15
MAX_EPOCHS = 45
PATIENCE = 8
MIN_DELTA = 0.0001
PREVIOUS_TEST_PCC = 0.5840636491775513
SEARCH_SPACE = {
    "learning_rate": [0.0003, 0.0007, 0.001, 0.002],
    "gamma": [0.92, 0.95, 0.98],
    "batch_size": [64, 128, 192],
    "hidden_size": [512, 1024, 1500],
    "blocks": [2, 3, 4],
    "dropout": [0.25, 0.40, 0.50, 0.65],
    "pca_variance": [0.90, 0.95, 0.99],
    "beta": [0.2, 0.4, 0.6, 0.8],
    "k": [3, 5, 8, 10],
    "temperature": [0.5, 1.0, 2.0],
    "auxiliary_weight": [0.003, 0.01, 0.03, 0.10],
    "negative_weight": [0.5, 1.0, 2.0],
}
EPOCH_COLUMNS = (
    "epoch", "learning_rate", "training_loss", "pearson_loss", "contrastive_loss",
    "validation_pearson_r", "best_weights_updated", "seconds",
)


def save_json(path, data):
    intermediate = path.with_suffix(path.suffix + ".tmp")
    intermediate.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    intermediate.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_parameters(config):
    model, training = config["model"], config["training"]
    return {
        "learning_rate": training["learning_rate"], "gamma": training["gamma"],
        "batch_size": training["batch_size"], "hidden_size": model["hidden_dim"][TASK_INDEX],
        "blocks": model["n_blocks"], "dropout": model["dropout_rate"],
        "pca_variance": PCA_VARIANCE, "beta": config["fusion_alpha"], "k": TOP_K,
        "temperature": TEMPERATURE,
        "auxiliary_weight": round(config["loss_alpha"][TASK_INDEX] * 0.1, 12),
        "negative_weight": NEGATIVE_WEIGHT,
    }


def read_split(path, names):
    rows = {name: [] for name in names}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            split = rows[row["split"]]
            if int(row["position"]) != len(split):
                raise ValueError("Split positions are not contiguous.")
            split.append(int(row["sample_row_0based"]))
    return tuple(np.asarray(rows[name], dtype=np.int64) for name in names)


def verify_split(splits, expected_sizes):
    if tuple(map(len, splits)) != expected_sizes:
        raise ValueError("Unexpected split sizes.")
    if not np.array_equal(np.sort(np.concatenate(splits)), np.arange(599)):
        raise ValueError("Split IDs must partition the complete set of 599 lines.")


def prepare_development_data(features, labels, train, validation, threads, pca_fractions):
    with threadpool_limits(limits=threads, user_api="blas"):
        scaler = StandardScaler().fit(features[train])
        scaled_train = scaler.transform(features[train])
        scaled_validation = scaler.transform(features[validation])
        transformations = {}
        for fraction in pca_fractions:
            pca = PCA(fraction, svd_solver="full")
            train_x = pca.fit_transform(scaled_train).astype(np.float32)
            validation_x = pca.transform(scaled_validation).astype(np.float32)
            transformations[fraction] = (torch.from_numpy(train_x), torch.from_numpy(validation_x), pca)
    return scaler, transformations, torch.from_numpy(labels[train]), torch.from_numpy(labels[validation])


def build_model(params, dimensions):
    return RAGP(dimensions, params["hidden_size"], params["blocks"], params["dropout"],
                params["beta"], params["k"], params["temperature"])


def validation_pcc(model, train_x, train_y, validation_x, validation_y):
    model.eval()
    with torch.inference_mode():
        prediction, _, _, _ = model(validation_x, train_x, train_y)
        prediction = prediction.double() - prediction.double().mean()
        centered_labels = validation_y.double() - validation_y.double().mean()
        coefficient = (torch.dot(prediction, centered_labels) /
                       (prediction.norm() * centered_labels.norm())).item()
    if not np.isfinite(coefficient):
        raise FloatingPointError("Undefined validation PCC.")
    return coefficient


def fit_trial(params, train_x, train_y, validation_x, validation_y):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = build_model(params, train_x.shape[1])
    dataset = TensorDataset(train_x, train_y, torch.arange(len(train_x)))
    batches = DataLoader(dataset, batch_size=params["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params["gamma"])
    best_pcc = float("-inf")
    logs = []
    for epoch in range(1, MAX_EPOCHS + 1):
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        losses = train_epoch(model, train_x, train_y, batches, optimizer, params["auxiliary_weight"],
                             params["negative_weight"], torch.device("cpu"))
        scheduler.step()
        score = validation_pcc(model, train_x, train_y, validation_x, validation_y)
        improved = score >= best_pcc + MIN_DELTA
        if improved:
            best_pcc, best_epoch = score, epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        logs.append((epoch, learning_rate, *losses, score, int(improved), time.perf_counter() - started))
        if epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE:
            break
    summary = {"best_validation_pcc": best_pcc, "best_epoch": best_epoch,
               "epochs_ran": len(logs), "epoch_15_validation_pcc": logs[MIN_EPOCHS - 1][5]}
    return summary, best_weights, logs


def tune(data_dir, original_split, result_dir, threads, *, trial_budget=TRIALS,
         startup_trials=STARTUP_TRIALS, tuned_parameters=None):
    features, labels, source, manifest = load_inputs(data_dir)
    development, test = read_split(original_split, ("train", "test"))
    verify_split((development, test), (479, 120))
    expected_development, expected_test = train_test_split(
        np.arange(599), test_size=0.2, random_state=source["seeds"]["task_seeds"][TASK_INDEX]
    )
    if not np.array_equal(test, expected_test) or not np.array_equal(development, expected_development):
        raise ValueError("The saved partition differs from the published seed split.")
    train, validation = train_test_split(development, test_size=96, random_state=VALIDATION_SPLIT_SEED)
    verify_split((train, validation, test), (383, 96, 120))
    result_dir.mkdir(parents=True, exist_ok=False)
    logs_dir = result_dir / "validation_curves"
    logs_dir.mkdir()
    split_path = result_dir / "split_indices.csv"
    write_csv(split_path, ("split", "position", "sample_row_0based"),
              ((name, pos, row) for name, ids in (("train", train), ("validation", validation), ("test", test))
               for pos, row in enumerate(ids)))
    scaler, transformations, train_y, validation_y = prepare_development_data(
        features, labels, train, validation, threads,
        SEARCH_SPACE["pca_variance"] if tuned_parameters is None or "pca_variance" in tuned_parameters else [PCA_VARIANCE],
    )
    defaults = default_parameters(source)
    search_space = SEARCH_SPACE if tuned_parameters is None else {
        name: SEARCH_SPACE[name] for name in tuned_parameters
    }
    sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True, n_startup_trials=startup_trials)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=optuna.pruners.NopPruner())
    study.enqueue_trial({name: defaults[name] for name in search_space})
    save_json(result_dir / "search_protocol.json", {
        "sampler": "Optuna multivariate TPE", "optuna_version": optuna.__version__,
        "completed_distinct_trials": trial_budget, "startup_completed_trials": startup_trials,
        "default_parameters": defaults, "search_space": search_space,
        "fixed_parameters": {name: value for name, value in defaults.items() if name not in search_space},
        "model_and_sampler_seed": SEED, "validation_split_seed": VALIDATION_SPLIT_SEED,
        "test_split_seed": source["seeds"]["task_seeds"][TASK_INDEX],
        "min_epochs": MIN_EPOCHS, "max_epochs": MAX_EPOCHS,
        "min_delta_pcc": MIN_DELTA, "patience_epochs": PATIENCE,
    })
    started = time.perf_counter()
    seen = set()
    duplicate_count = 0
    summaries = []
    best = None
    best_order = (float("inf"), float("inf"), float("inf"))
    columns = ("trial", "phase", "best_validation_pcc", "best_epoch", "epochs_ran",
               "epoch_15_validation_pcc", "seconds", *SEARCH_SPACE)
    with (result_dir / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        while len(summaries) < trial_budget:
            trial = study.ask()
            params = {**defaults, **{name: trial.suggest_categorical(name, choices)
                                     for name, choices in search_space.items()}}
            identity = tuple(params.values())
            if identity in seen:
                # Failed records are excluded from Optuna's TPE fitting and startup count.
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                duplicate_count += 1
                if duplicate_count >= 5000:
                    raise RuntimeError("Too many repeated proposals from the sampler.")
                continue
            seen.add(identity)
            number = len(summaries) + 1
            phase = "default" if number == 1 else "random" if number <= startup_trials else "tpe"
            trial_started = time.perf_counter()
            train_x, validation_x, pca = transformations[params["pca_variance"]]
            summary, weights, logs = fit_trial(params, train_x, train_y, validation_x, validation_y)
            score = summary["best_validation_pcc"]
            order = (-score, summary["best_epoch"], number)
            study.tell(trial, score)
            write_csv(logs_dir / f"trial_{number:03}.csv", EPOCH_COLUMNS, logs)
            summary.update(trial=number, phase=phase, seconds=time.perf_counter() - trial_started)
            writer.writerow({**summary, **params})
            stream.flush()
            summaries.append(summary)
            if order < best_order:
                best_order = order
                best = {**summary, "parameters": params, "pca_dimensions": train_x.shape[1],
                        "pca_variance_explained": float(pca.explained_variance_ratio_.sum())}
                torch.save(weights, result_dir / "selected_model.pt")
                np.savez_compressed(result_dir / "selected_preprocessing.npz", scaler_mean=scaler.mean_,
                                    scaler_scale=scaler.scale_, pca_mean=pca.mean_,
                                    pca_components=pca.components_)
            print(f"Trial {number:03}/{trial_budget} [{phase}] | validation PCC {score:.6f} | "
                  f"best epoch {summary['best_epoch']:02}/{summary['epochs_ran']:02} | "
                  f"study best {-best_order[0]:.6f}", flush=True)
    if len(seen) != trial_budget or best["best_validation_pcc"] != study.best_value:
        raise RuntimeError("Selected model does not match the completed study.")
    save_json(result_dir / "locked_selection.json", {
        "selected": best, "default_trial": summaries[0], "completed_trials": len(summaries),
        "duplicates_skipped": duplicate_count, "search_seconds": time.perf_counter() - started,
        "split_sizes": {"train": 383, "validation": 96, "test": 120},
        "reference_pool": "training split only", "cpu_threads": threads,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "scikit_learn": sklearn.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "optuna": optuna.__version__},
        "data_source": {"repository_commit": REPOSITORY_COMMIT, "inputs": manifest},
        "artifact_sha256": {name: sha256(result_dir / name) for name in
                            ("selected_model.pt", "selected_preprocessing.npz", "split_indices.csv", "trials.csv")},
    })
    print(f"Locked trial {best['trial']} at epoch {best['best_epoch']} with validation PCC "
          f"{best['best_validation_pcc']:.6f}.", flush=True)


def test_once(data_dir, result_dir):
    lock = json.loads((result_dir / "locked_selection.json").read_text(encoding="utf-8"))
    if lock["completed_trials"] != TRIALS:
        raise ValueError("Final testing requires a completed 100-trial study.")
    for name, digest in lock["artifact_sha256"].items():
        if sha256(result_dir / name) != digest:
            raise ValueError(f"The locked file changed: {name}")
    train, validation, test = read_split(result_dir / "split_indices.csv", ("train", "validation", "test"))
    verify_split((train, validation, test), (383, 96, 120))
    features, labels, _, manifest = load_inputs(data_dir)
    if manifest != lock["data_source"]["inputs"]:
        raise ValueError("Test input versions differ from those locked during tuning.")
    selection = lock["selected"]
    threads = lock["cpu_threads"]
    torch.set_num_threads(threads)
    with np.load(result_dir / "selected_preprocessing.npz") as state:
        rows = np.concatenate((train, test))
        scaled = (features[rows] - state["scaler_mean"]) / state["scaler_scale"]
        components = state["pca_components"]
        with threadpool_limits(limits=threads, user_api="blas"):
            transformed = scaled @ components.T - state["pca_mean"] @ components.T
    transformed = torch.from_numpy(transformed.astype(np.float32))
    train_x, test_x = transformed[:len(train)], transformed[len(train):]
    model = build_model(selection["parameters"], train_x.shape[1])
    model.load_state_dict(torch.load(result_dir / "selected_model.pt", map_location="cpu", weights_only=True))
    test_dir = result_dir / "final_test"
    test_dir.mkdir(exist_ok=False)
    started = time.perf_counter()
    score = evaluate(model, train_x, torch.from_numpy(labels[train]), test_x, labels[test], train, test, test_dir)
    save_json(test_dir / "metrics.json", {
        "experiment": "Wheat599 Env4 full RAGP, Optuna multivariate TPE",
        "test_pearson_r": score, "paper_pearson_r": PAPER_PCC,
        "previous_fixed_epoch_test_pearson_r": PREVIOUS_TEST_PCC,
        "difference_from_paper": score - PAPER_PCC,
        "difference_from_previous_run": score - PREVIOUS_TEST_PCC,
        "test_evaluation_count": 1, "selected_trial": selection["trial"],
        "selected_epoch": selection["best_epoch"],
        "selected_validation_pcc": selection["best_validation_pcc"],
        "default_epoch_15_validation_pcc": lock["default_trial"]["epoch_15_validation_pcc"],
        "default_early_stopping_validation_pcc": lock["default_trial"]["best_validation_pcc"],
        "test_samples": len(test), "test_seconds_including_csv_export": time.perf_counter() - started,
    })
    print(f"Single final test | PCC {score:.8f} | {len(test)} held-out lines", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Tune and evaluate Wheat599 Env4 RAGP.")
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("tune", help="Search using only training and validation data.")
    search.add_argument("--original-split", type=Path, required=True)
    search.add_argument("--threads", type=int, default=4)
    test = commands.add_parser("test", help="Evaluate the locked selection once.")
    for command in (search, test):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.command == "tune":
        torch.set_num_threads(args.threads)
        tune(args.data_dir, args.original_split, args.result_dir, args.threads)
    else:
        test_once(args.data_dir, args.result_dir)


if __name__ == "__main__":
    main()
