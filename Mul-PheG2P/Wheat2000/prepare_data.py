import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRAITS = ("TGW", "TW", "GrL", "GrW", "GrH", "GrP")
HEADERS = ("tkw", "testw", "length", "width", "Hard", "Prot")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    source = ROOT / "data"
    index = json.loads((source / "source_index.json").read_text(encoding="utf-8-sig"))
    expected_hash = next(item["lfs"]["oid"] for item in index if item["path"].endswith("2000gene.pkl"))
    gene_file = source / "2000gene.pkl"
    gene_hash = sha256(gene_file)
    if gene_hash != expected_hash:
        raise ValueError("Genotype download does not match the published SHA-256")

    # pd.read_pickle includes compatibility handling for older pandas indices.
    genotype = pd.read_pickle(gene_file)
    if genotype.shape != (2000, 33709):
        raise ValueError(f"Unexpected genotype dimensions {genotype.shape}")
    x = genotype.to_numpy(dtype=np.float32)
    finite = np.isfinite(x)
    binary = (x == 0) | (x == 1)
    if not np.all(binary | ~finite):
        raise ValueError("Unexpected finite genotype values outside the source 0/1 encoding")

    columns = {}
    hashes = {"2000gene.pkl": gene_hash}
    for number, (trait, expected_header) in enumerate(zip(TRAITS, HEADERS), start=1):
        file = source / f"2000_{number}_phe.txt"
        table = pd.read_csv(file)
        if table.shape != (2000, 1) or table.columns.tolist() != [expected_header]:
            raise ValueError(f"Unexpected phenotype shape or header in {file.name}")
        columns[trait] = table.iloc[:, 0].to_numpy(dtype=np.float64)
        hashes[file.name] = sha256(file)

    y = pd.DataFrame(columns)
    output = ROOT / "inputs"
    output.mkdir(exist_ok=True)
    np.save(output / "genotype.npy", x)
    y.to_csv(output / "phenotypes.csv", index=False)
    pd.DataFrame({"sample_row": np.arange(1, 2001), "source_index": genotype.index}).to_csv(output / "sample_rows.csv", index=False)
    profile = {
        "dataset_revision": "fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96",
        "genotype_shape": list(x.shape),
        "genotype_nan": int(np.isnan(x).sum()),
        "genotype_inf": int(np.isinf(x).sum()),
        "genotype_ones": int((x == 1).sum()),
        "phenotype_headers": dict(zip(TRAITS, HEADERS)),
        "phenotype_nan": y.isna().sum().to_dict(),
        "phenotype_inf": {trait: int(np.isinf(y[trait]).sum()) for trait in TRAITS},
        "phenotype_mean": y.mean().to_dict(),
        "phenotype_sample_sd": y.std(ddof=1).to_dict(),
        "source_sha256": hashes,
        "sample_alignment": "Original row order preserved across files from the same DNNGP release. Phenotype files do not provide separate sample IDs.",
        "additional_marker_filtering": "none",
        "additional_phenotype_scaling_before_pretraining": "none",
    }
    (output / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2), flush=True)


if __name__ == "__main__":
    main()
