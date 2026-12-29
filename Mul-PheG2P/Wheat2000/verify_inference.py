import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from predict_tgw import predict

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "holdout_results")
    args = parser.parse_args()
    torch.set_num_threads(4)
    indices = np.load(args.results / "test_idx.npy")
    genotype = np.load(ROOT / "inputs" / "genotype.npy", mmap_mode="r")
    reloaded = predict(genotype[indices], args.results, torch.device("cpu"))
    original = pd.read_csv(args.results / "test_predictions.csv")
    assert np.array_equal(original["sample_row"].to_numpy(), indices + 1)
    differences = np.abs(reloaded.to_numpy() - original[reloaded.columns].to_numpy()).max(axis=0)
    if not np.isfinite(differences).all() or differences.max() >= 0.0005:
        raise ValueError("CPU reload did not reproduce the stored predictions")
    with (args.results / "fusion_inference.pth").open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"n_test": len(indices), "fusion_inference_sha256": model_hash, "max_absolute_difference": dict(zip(reloaded.columns, differences.tolist()))}
    (args.results / "inference_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
