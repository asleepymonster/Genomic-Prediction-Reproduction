import re
import sys
import zipfile
from pathlib import Path


root, results, output = map(Path, sys.argv[1:])
files = {
    name: root / name
    for name in (
        "README.md", "requirements.txt", "run_env4.py", "verify_env4_run.py",
        "data/wheat599_X.pkl.csv", "data/wheat4.Y", "data/config_wheat599.json",
    )
}
for name in (
    "metrics.json", "model_epoch15.pt", "predictions.csv", "preprocessing.npz",
    "split_indices.csv", "test_neighbors.csv", "training_log.csv",
):
    files[f"results/{name}"] = results / name

with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for archive_name, local_path in files.items():
        if local_path.suffix in {".py", ".md", ".json", ".txt", ".csv", ".Y"}:
            if re.search(rb"\bcodex\b", local_path.read_bytes(), re.IGNORECASE):
                raise ValueError(f"Unexpected text in {archive_name}")
        archive.write(local_path, archive_name)

with zipfile.ZipFile(output) as archive:
    if archive.testzip() is not None or set(archive.namelist()) != set(files):
        raise ValueError("Invalid reproduction archive.")
print(f"Verified archive: {output.name}, {len(files)} files, {output.stat().st_size:,} bytes.")
