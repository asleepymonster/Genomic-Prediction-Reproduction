import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from run_env4 import PCA_VARIANCE, PAPER_PCC, evaluate, load_inputs, train_epoch, write_csv
from search_refit200 import STARTUP_TRIALS, TRIAL_BUDGET
from tune_env4 import SEED, PREVIOUS_TEST_PCC, build_model, read_split, save_json, sha256
from verify_tuning import validate_search


PREVIOUS_TUNED_TEST_PCC = 0.5810281038284302
REFIT_COLUMNS = ("epoch", "learning_rate", "training_loss", "pearson_loss", "contrastive_loss", "seconds")


def refit(data_dir, original_split, output):
    lock, train, test = validate_search(output, original_split, TRIAL_BUDGET, STARTUP_TRIALS)
    _, validation, _ = read_split(output / "split_indices.csv", ("train", "validation", "test"))
    development, _ = read_split(original_split, ("train", "test"))
    if len(development) != 479 or set(development) != set(train) | set(validation):
        raise ValueError("Full refit data must be exactly the union of training and validation data.")
    features, labels, _, inputs = load_inputs(data_dir)
    if inputs != lock["data_source"]["inputs"]:
        raise ValueError("Refit inputs differ from the files used during tuning.")
    selection = lock["selected"]
    params = selection["parameters"]
    if params["pca_variance"] != PCA_VARIANCE:
        raise ValueError("The selected PCA threshold must be 95%.")
    epochs = selection["best_epoch"]
    threads = lock["cpu_threads"]
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    refit_dir = output / "full_refit"
    refit_dir.mkdir(exist_ok=False)
    started = time.perf_counter()

    with threadpool_limits(limits=threads, user_api="blas"):
        scaler = StandardScaler().fit(features[development])
        scaled = scaler.transform(features[development])
        pca = PCA(PCA_VARIANCE, svd_solver="full")
        reference_x = torch.from_numpy(pca.fit_transform(scaled).astype(np.float32))
    reference_y = torch.from_numpy(labels[development])
    model = build_model(params, reference_x.shape[1])
    dataset = TensorDataset(reference_x, reference_y, torch.arange(len(development)))
    batches = DataLoader(dataset, batch_size=params["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params["gamma"])
    log = []
    device = torch.device("cpu")
    for epoch in range(1, epochs + 1):
        tick = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        losses = train_epoch(model, reference_x, reference_y, batches, optimizer, params["auxiliary_weight"],
                             params["negative_weight"], device)
        scheduler.step()
        log.append((epoch, learning_rate, *losses, time.perf_counter() - tick))

    torch.save(model.state_dict(), refit_dir / "model.pt")
    np.savez_compressed(refit_dir / "preprocessing.npz", scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        pca_mean=pca.mean_, pca_components=pca.components_, reference_x=reference_x.numpy(),
                        reference_rows=development)
    write_csv(refit_dir / "training_log.csv", REFIT_COLUMNS, log)
    save_json(refit_dir / "manifest.json", {
        "selected_trial": selection["trial"], "fixed_epochs": epochs, "model_seed": SEED,
        "parameters": params, "trained_from_scratch": True, "early_stopping": False,
        "refit_training_samples": len(development), "reference_pool_samples": len(development),
        "heldout_test_samples": len(test), "pca_dimensions": reference_x.shape[1],
        "pca_variance_explained": float(pca.explained_variance_ratio_.sum()),
        "elapsed_seconds": time.perf_counter() - started,
        "selection_sha256": sha256(output / "locked_selection.json"),
        "artifacts_sha256": {name: sha256(refit_dir / name) for name in
                             ("model.pt", "preprocessing.npz", "training_log.csv")},
    })
    print(f"Full refit complete | trial {selection['trial']} | {epochs} fixed epochs | "
          f"{len(development)} lines | {reference_x.shape[1]} PCA components", flush=True)


def test_refit(data_dir, original_split, output):
    lock, train, test = validate_search(output, original_split, TRIAL_BUDGET, STARTUP_TRIALS)
    _, validation, _ = read_split(output / "split_indices.csv", ("train", "validation", "test"))
    refit_dir = output / "full_refit"
    manifest = json.loads((refit_dir / "manifest.json").read_text(encoding="utf-8"))
    selection = lock["selected"]
    if manifest["selection_sha256"] != sha256(output / "locked_selection.json"):
        raise ValueError("Selection changed after the full refit.")
    if (manifest["parameters"], manifest["fixed_epochs"]) != (selection["parameters"], selection["best_epoch"]):
        raise ValueError("The refit did not use the locked parameters and epoch count.")
    for name, digest in manifest["artifacts_sha256"].items():
        if sha256(refit_dir / name) != digest:
            raise ValueError(f"Refit artifact changed: {name}")

    features, labels, _, inputs = load_inputs(data_dir)
    if inputs != lock["data_source"]["inputs"]:
        raise ValueError("Test inputs differ from the locked files.")
    threads = lock["cpu_threads"]
    torch.set_num_threads(threads)
    with np.load(refit_dir / "preprocessing.npz") as state:
        development = state["reference_rows"]
        if len(development) != 479 or set(development) != set(train) | set(validation):
            raise ValueError("The stored reference pool differs from the complete development set.")
        reference_x = torch.from_numpy(state["reference_x"])
        scaled = (features[test] - state["scaler_mean"]) / state["scaler_scale"]
        components = state["pca_components"]
        with threadpool_limits(limits=threads, user_api="blas"):
            test_x = scaled @ components.T - state["pca_mean"] @ components.T
    model = build_model(selection["parameters"], reference_x.shape[1])
    model.load_state_dict(torch.load(refit_dir / "model.pt", map_location="cpu", weights_only=True))
    test_dir = output / "final_test"
    test_dir.mkdir(exist_ok=False)
    score = evaluate(model, reference_x, torch.from_numpy(labels[development]),
                     torch.from_numpy(test_x.astype(np.float32)), labels[test], development, test, test_dir)
    save_json(test_dir / "metrics.json", {
        "experiment": "Wheat599 Env4 RAGP, 200 trials and full refit",
        "test_pearson_r": score, "test_evaluation_count": 1, "test_samples": len(test),
        "selected_trial": selection["trial"], "selected_epoch": selection["best_epoch"],
        "selected_validation_pcc": selection["best_validation_pcc"],
        "default_epoch_15_validation_pcc": lock["default_trial"]["epoch_15_validation_pcc"],
        "default_early_stopping_validation_pcc": lock["default_trial"]["best_validation_pcc"],
        "refit_training_samples": len(development), "paper_pearson_r": PAPER_PCC,
        "previous_fixed_epoch_test_pcc": PREVIOUS_TEST_PCC,
        "previous_tuned_test_pcc": PREVIOUS_TUNED_TEST_PCC,
        "difference_from_paper": score - PAPER_PCC,
        "difference_from_previous_fixed_epoch": score - PREVIOUS_TEST_PCC,
        "difference_from_previous_tuned": score - PREVIOUS_TUNED_TEST_PCC,
    })
    print(f"Single final test | PCC {score:.8f} | {len(test)} held-out lines", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Refit the selected Wheat599 Env4 configuration.")
    parser.add_argument("phase", choices=("refit", "test"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--original-split", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()
    phase = refit if args.phase == "refit" else test_refit
    phase(args.data_dir, args.original_split, args.result_dir)


if __name__ == "__main__":
    main()
