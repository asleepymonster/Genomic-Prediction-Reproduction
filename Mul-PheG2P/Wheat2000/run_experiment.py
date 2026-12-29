import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
TRAITS = ["TGW", "TW", "GrL", "GrW", "GrH", "GrP"]
sys.path.insert(0, str(ROOT / "author_code"))
from modules import fusion, pretrain
from utils.data_loader import load_data
from sklearn.model_selection import train_test_split


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def checkpoint_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "xpu":
        torch.xpu.manual_seed_all(seed)


def resolve_device(name):
    if name == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is unavailable")
        return torch.device("xpu:0"), torch.xpu.get_device_name(0)
    if name == "dml":
        import torch_directml
        return torch_directml.device(0), torch_directml.device_name(0).strip("\x00")
    return torch.device("cpu"), "CPU"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "xpu", "dml"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke-epochs", type=int)
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    output = cli.output or ROOT / ("holdout_smoke" if cli.smoke_epochs else "holdout_results")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cli.threads)
    torch.set_num_interop_threads(1)
    device, device_name = resolve_device(cli.device)
    pre_epochs = cli.smoke_epochs or 300
    fusion_epochs = cli.smoke_epochs or 200
    configuration = {
        "author_commit": "e20ca6847c7dec6ce80386e94df4378ad2d1fbec",
        "data_revision": "fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96",
        "target_trait": "TGW", "source_traits": TRAITS,
        "input_len": 33709, "hidden_dim": 128, "conv_channels": 32,
        "kernel_size": 7, "stride": 2, "pretrain_epoch": pre_epochs,
        "fu_epoch": fusion_epochs, "batch_size": 32, "lr": 0.001,
        "evaluation": "single_holdout", "split_seed": 42, "threads": cli.threads,
        "device": str(device), "device_name": device_name,
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "seed_rule": "42 + source_index; fusion uses source_index=6",
        "missing_values": "Unchanged author pretrain and embedding-fusion rules",
        "fusion_mode": "embedding", "apply_calibration": True,
        "patience": 50, "fusion_dropout": 0.5, "weight_decay": 0.0005,
        "attn_entropy_lambda": 0.001, "fusion_loss": "SmoothL1(beta=0.5) plus attention regularizer",
    }
    manifest = output / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != configuration:
        raise ValueError("Existing output was created with a different configuration")
    write_json(manifest, configuration)
    x, y = load_data(str(ROOT / "inputs" / "genotype.npy"), str(ROOT / "inputs" / "phenotypes.csv"))
    if x.shape != (2000, 33709) or y.columns.tolist() != TRAITS:
        raise ValueError("Prepared data does not match this experiment")
    train_val_idx, test_idx = train_test_split(np.arange(len(x)), test_size=0.2, random_state=42)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.2, random_state=42)
    for name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        np.save(output / f"{name}_idx.npy", indices)
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx, test_idx])), np.arange(len(x)))
    print(json.dumps(configuration, indent=2), flush=True)
    started = time.monotonic()

    args = dict(configuration, device=device, output=str(output))
    print(f"SINGLE HOLDOUT | train={len(train_idx)} validation={len(val_idx)} test={len(test_idx)}", flush=True)

    for index, trait in enumerate(TRAITS):
        marker = output / f"pretrain_{trait}.done.json"
        checkpoint = output / f"pretrain_{trait}.pth"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved["sha256"] != checkpoint_hash(checkpoint):
                raise ValueError(f"Checkpoint changed after completion: {checkpoint}")
            print(f"RESUME completed trait={trait}", flush=True)
            continue
        seed = 42 + index
        seed_everything(seed, device)
        write_json(output / "progress.json", {"stage": "pretrain", "trait": trait, "elapsed_seconds": time.monotonic() - started})
        trait_started = time.monotonic()
        pretrain.train(x, y, [trait], train_idx, val_idx, args)
        write_json(marker, {"trait": trait, "seed": seed, "seconds": time.monotonic() - trait_started, "sha256": checkpoint_hash(checkpoint)})
        print(f"COMPLETED trait={trait} seconds={time.monotonic() - trait_started:.1f}", flush=True)

    fusion_marker = output / "fusion.done.json"
    if not fusion_marker.exists():
        seed_everything(48, device)
        write_json(output / "progress.json", {"stage": "fusion", "elapsed_seconds": time.monotonic() - started})
        fusion_started = time.monotonic()
        result = fusion.train(x, y, "TGW", TRAITS, train_idx, val_idx, test_idx, args)
        write_json(fusion_marker, {"seconds": time.monotonic() - fusion_started, "test_calibrated": result["test_cal"], "test_raw": result["test_raw"], "prediction_sha256": checkpoint_hash(output / "test_predictions.csv")})
    write_json(output / "progress.json", {"stage": "completed", "elapsed_seconds": time.monotonic() - started})
    print("COMPLETED SINGLE HOLDOUT", flush=True)


if __name__ == "__main__":
    main()
