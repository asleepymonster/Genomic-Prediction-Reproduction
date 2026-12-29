import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from tune_env4 import (
    MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE, SEARCH_SPACE, STARTUP_TRIALS, TRIALS,
    read_split, sha256, verify_split,
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def validate_search(folder, original_split, trial_budget=TRIALS, startup_trials=STARTUP_TRIALS):
    protocol = json.loads((folder / "search_protocol.json").read_text(encoding="utf-8"))
    lock = json.loads((folder / "locked_selection.json").read_text(encoding="utf-8"))
    trials = read_csv(folder / "trials.csv")
    assert len(trials) == lock["completed_trials"] == trial_budget
    assert len({tuple(trial[key] for key in SEARCH_SPACE) for trial in trials}) == trial_budget
    assert [trial["phase"] for trial in trials] == ["default"] + ["random"] * (startup_trials - 1) + ["tpe"] * (trial_budget - startup_trials)
    assert all(float(trials[0][key]) == value for key, value in protocol["default_parameters"].items())
    assert all(float(trial[key]) == value for trial in trials
               for key, value in protocol.get("fixed_parameters", {}).items())
    assert all(sha256(folder / name) == digest for name, digest in lock["artifact_sha256"].items())
    train, validation, test = read_split(folder / "split_indices.csv", ("train", "validation", "test"))
    verify_split((train, validation, test), (383, 96, 120))
    original_train, original_test = read_split(original_split, ("train", "test"))
    assert np.array_equal(original_test, test)
    assert set(original_train) == set(train) | set(validation)
    for number, trial in enumerate(trials, start=1):
        epochs = read_csv(folder / "validation_curves" / f"trial_{number:03}.csv")
        assert int(trial["trial"]) == number
        assert MIN_EPOCHS <= len(epochs) == int(trial["epochs_ran"]) <= MAX_EPOCHS
        assert float(trial["epoch_15_validation_pcc"]) == float(epochs[14]["validation_pearson_r"])
        best_pcc = float("-inf")
        for epoch, row in enumerate(epochs, start=1):
            score = float(row["validation_pearson_r"])
            improvement = score >= best_pcc + MIN_DELTA
            assert int(row["epoch"]) == epoch and int(row["best_weights_updated"]) == int(improvement)
            if improvement:
                best_epoch, best_pcc = epoch, score
            if epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE:
                assert epoch == len(epochs)
        assert (best_epoch, best_pcc) == (int(trial["best_epoch"]), float(trial["best_validation_pcc"]))
    selected = min(trials, key=lambda row: (-float(row["best_validation_pcc"]), int(row["best_epoch"]), int(row["trial"])))
    assert int(selected["trial"]) == lock["selected"]["trial"]
    assert int(selected["best_epoch"]) == lock["selected"]["best_epoch"]
    assert all(float(selected[key]) == value for key, value in lock["selected"]["parameters"].items())
    return lock, train, test


def validate_final_test(folder, lock, train, test):
    metrics = json.loads((folder / "final_test" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_evaluation_count"] == 1
    selection = lock["selected"]
    assert metrics["selected_trial"] == selection["trial"]
    assert metrics["selected_epoch"] == selection["best_epoch"]
    predictions = read_csv(folder / "final_test" / "predictions.csv")
    assert np.array_equal([int(row["sample_row_0based"]) for row in predictions], test)
    pairs = np.asarray([(float(row["observed_env4"]), float(row["prediction"])) for row in predictions])
    verified_pcc = np.corrcoef(pairs.T)[0, 1]
    assert np.isclose(verified_pcc, metrics["test_pearson_r"], rtol=1e-6, atol=1e-7)
    k = selection["parameters"]["k"]
    neighbors = read_csv(folder / "final_test" / "test_neighbors.csv")
    assert len(neighbors) == k * len(test)
    train_ids = set(train)
    for i, query in enumerate(test):
        rows = neighbors[i * k:(i + 1) * k]
        assert {int(row["sample_row_0based"]) for row in rows} == {query}
        assert [int(row["rank"]) for row in rows] == list(range(1, k + 1))
        ids = {int(row["reference_row_0based"]) for row in rows}
        assert len(ids) == k and ids <= train_ids
        assert abs(sum(float(row["weight"]) for row in rows) - 1.0) < 1e-6
    print(f"Verified final PCC from saved predictions: {verified_pcc:.8f}.")


def package_run(source, folder, original_split, archive):
    files = {"README.md": source / "TUNING.md", "original_split.csv": original_split}
    for name in ("run_env4.py", "tune_env4.py", "requirements.txt", "data/config_wheat599.json",
                 "data/wheat599_X.pkl.csv", "data/wheat4.Y"):
        files[name] = source / name
    for path in folder.rglob("*"):
        if path.is_file():
            files[f"results/{path.relative_to(folder).as_posix()}"] = path
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for name, path in files.items():
            target.write(path, name)
    with zipfile.ZipFile(archive) as target:
        assert target.testzip() is None and set(target.namelist()) == set(files)
    shutil.copyfile(source / "TUNING.md", folder / "README.md")
    print(f"Verified archive: {archive.name}, {len(files)} files, {archive.stat().st_size:,} bytes.")


if __name__ == "__main__":
    folder, split = map(Path, sys.argv[1:3])
    lock, train, test = validate_search(folder, split)
    print(f"Verified {TRIALS} different configurations and all early-stopping curves.")
    if len(sys.argv) > 3:
        validate_final_test(folder, lock, train, test)
        package_run(Path(__file__).parent, folder, split, Path(sys.argv[3]))
