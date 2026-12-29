import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from run_env4 import PCA_VARIANCE, load_inputs
from search_refit200 import STARTUP_TRIALS, TRIAL_BUDGET, TUNED_PARAMETERS
from tune_env4 import read_split, sha256
from verify_tuning import read_csv, validate_final_test, validate_search


def verify_artifacts(output, data_dir, original_split):
    lock, _, test = validate_search(output, original_split, TRIAL_BUDGET, STARTUP_TRIALS)
    protocol = json.loads((output / "search_protocol.json").read_text(encoding="utf-8"))
    assert set(protocol["search_space"]) == set(TUNED_PARAMETERS)
    assert protocol["fixed_parameters"] == {"pca_variance": PCA_VARIANCE}
    development, _ = read_split(original_split, ("train", "test"))
    refit = output / "full_refit"
    manifest = json.loads((refit / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection_sha256"] == sha256(output / "locked_selection.json")
    assert manifest["parameters"] == lock["selected"]["parameters"]
    assert manifest["fixed_epochs"] == lock["selected"]["best_epoch"]
    assert all(sha256(refit / name) == value for name, value in manifest["artifacts_sha256"].items())
    assert [int(row["epoch"]) for row in read_csv(refit / "training_log.csv")] == list(range(1, manifest["fixed_epochs"] + 1))
    assert manifest["trained_from_scratch"] and not manifest["early_stopping"]
    assert manifest["refit_training_samples"] == manifest["reference_pool_samples"] == 479
    features, labels, _, _ = load_inputs(data_dir)
    with np.load(refit / "preprocessing.npz") as state:
        assert np.array_equal(state["reference_rows"], development)
        assert np.allclose(state["scaler_mean"], features[development].mean(axis=0))
        assert state["reference_x"].shape == (len(development), manifest["pca_dimensions"])
    predictions = read_csv(output / "final_test" / "predictions.csv")
    assert np.allclose([float(row["observed_env4"]) for row in predictions], labels[test])
    validate_final_test(output, lock, development, test)
    print(f"Verified {TRIAL_BUDGET} distinct trials, refit on 479 lines, and one final test.")


def package_experiment(output, data_dir, original_split, full_zip, report_zip):
    source = Path(__file__).parent
    files = {"README.md": source / "REFIT200.md", "original_split.csv": original_split}
    for name in ("run_env4.py", "tune_env4.py", "verify_tuning.py",
                 "search_refit200.py", "refit_env4.py", "verify_refit200.py", "requirements.txt"):
        files[name] = source / name
    for name in ("config_wheat599.json", "wheat599_X.pkl.csv", "wheat4.Y"):
        files[f"data/{name}"] = data_dir / name
    for path in output.rglob("*"):
        if path.is_file():
            files[f"results/{path.relative_to(output).as_posix()}"] = path

    report_files = {name: path for name, path in files.items()
                    if name != "data/wheat599_X.pkl.csv" and path.suffix not in {".pt", ".npz"}}
    for archive, members in ((full_zip, files), (report_zip, report_files)):
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for name, path in members.items():
                bundle.write(path, name)
        with zipfile.ZipFile(archive) as bundle:
            assert bundle.testzip() is None and set(bundle.namelist()) == set(members)
        print(f"Verified archive: {archive.name} | {len(members)} files | {archive.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description="Audit and package the 200-trial experiment.")
    for name in ("result-dir", "data-dir", "original-split", "full-zip", "report-zip"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verify_artifacts(args.result_dir, args.data_dir, args.original_split)
    package_experiment(args.result_dir, args.data_dir, args.original_split, args.full_zip, args.report_zip)


if __name__ == "__main__":
    main()
