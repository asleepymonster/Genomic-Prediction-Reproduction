import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_env4 import RAGP, load_inputs


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


data_dir, results_dir = map(Path, sys.argv[1:])
features, phenotype, config, _ = load_inputs(data_dir)
metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
splits = read_rows(results_dir / "split_indices.csv")
train = np.array([int(row["sample_row_0based"]) for row in splits if row["split"] == "train"])
test = np.array([int(row["sample_row_0based"]) for row in splits if row["split"] == "test"])
assert len(train) == 479 and len(test) == 120
assert np.array_equal(np.sort(np.concatenate((train, test))), np.arange(599))
predictions = read_rows(results_dir / "predictions.csv")
assert np.array_equal([int(row["sample_row_0based"]) for row in predictions], test)
observed = np.array([float(row["observed_env4"]) for row in predictions])
estimated = np.array([float(row["prediction"]) for row in predictions])
assert np.allclose(observed, phenotype[test], rtol=1e-7, atol=1e-8)
verified_pcc = np.corrcoef(observed, estimated)[0, 1]
assert abs(verified_pcc - metrics["test_pearson_r"]) < 2e-7
assert [int(row["epoch"]) for row in read_rows(results_dir / "training_log.csv")] == list(range(1, 16))

neighbors = read_rows(results_dir / "test_neighbors.csv")
assert len(neighbors) == len(test) * 5
train_set = set(train)
for i, query_id in enumerate(test):
    group = neighbors[5 * i:5 * (i + 1)]
    assert {int(row["sample_row_0based"]) for row in group} == {query_id}
    assert [int(row["rank"]) for row in group] == list(range(1, 6))
    references = {int(row["reference_row_0based"]) for row in group}
    assert len(references) == 5 and references <= train_set
    assert abs(sum(float(row["weight"]) for row in group) - 1) < 1e-6

with np.load(results_dir / "preprocessing.npz") as preprocessing:
    assert np.array_equal(preprocessing["train_rows"], train)
    assert np.array_equal(preprocessing["test_rows"], test)
    assert np.allclose(preprocessing["scaler_mean"], features[train].mean(axis=0))
    assert preprocessing["pca_components"].shape == (metrics["pca_dimensions"], 1279)
    assert metrics["pca_variance_explained"] >= 0.95

torch.set_num_threads(4)
model = RAGP(metrics["pca_dimensions"], 1500, 3, 0.5, 0.4).eval()
model.load_state_dict(torch.load(results_dir / "model_epoch15.pt", map_location="cpu", weights_only=True))
print(f"Verified PCC: {verified_pcc:.8f}; 599 disjoint sample assignments, 600 valid neighbors, 15 epochs, readable checkpoint.")
