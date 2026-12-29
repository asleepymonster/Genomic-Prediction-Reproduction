import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import rdata
import torch


def prepare_inputs(source, directory):
    data = rdata.read_rda(source)
    genotype = data["wheat.X"]
    phenotype = data["wheat.Y"]
    if genotype.shape != (599, 1279) or phenotype.shape != (599, 4):
        raise ValueError(f"Unexpected BGLR dimensions: {genotype.shape}, {phenotype.shape}")

    # BGLR distributes the two matrices together in matching sample order.
    x = np.asarray(genotype, dtype=np.float32)
    y = np.asarray(phenotype, dtype=np.float64)
    if not np.isin(x, [0, 1]).all() or not np.isfinite(y).all():
        raise ValueError("Expected binary markers and complete phenotypes")

    directory.mkdir(parents=True, exist_ok=True)
    geno_path = directory / "wheat599_genotype.npy"
    pheno_path = directory / "wheat599_phenotype.csv"
    np.save(geno_path, x)
    pd.DataFrame(y, columns=["ENV1", "ENV2", "ENV3", "ENV4"]).to_csv(pheno_path, index=False)
    print(f"Input: {x.shape[0]} lines, {x.shape[1]} markers, {y.shape[1]} environments")
    print(f"Phenotype sample SD: {y.std(axis=0, ddof=1)}")
    return geno_path, pheno_path


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=here / "data" / "wheat.RData")
    parser.add_argument("--author-code", type=Path, default=here / "Mul-PheG2P-main")
    parser.add_argument("--output", type=Path, default=here / "wheat599_results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, help="Override all stages for a short trial")
    args = parser.parse_args()

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")

    output = args.output.resolve()
    geno, pheno = prepare_inputs(args.source, output / "inputs")
    sys.path.insert(0, str(args.author_code.resolve()))
    import train

    train.Config.geno_path = str(geno)
    train.Config.pheno_path = str(pheno)
    train.Config.target_trait = "ENV1"
    train.Config.source_traits = ["ENV2", "ENV3", "ENV4"]
    train.Config.input_len = 1279
    train.Config.output_dir = str(output)
    if args.epochs is not None:
        train.Config.direct_epochs = args.epochs
        train.Config.pretrain_epochs = args.epochs
        train.Config.finetune_epochs = args.epochs
        train.Config.fusion_epochs = args.epochs
    train.main()


if __name__ == "__main__":
    main()
