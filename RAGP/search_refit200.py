import argparse
from pathlib import Path

import optuna
import torch

from tune_env4 import SEARCH_SPACE, tune

TRIAL_BUDGET = 200
STARTUP_TRIALS = 1
TUNED_PARAMETERS = tuple(name for name in SEARCH_SPACE if name != "pca_variance")


def main():
    parser = argparse.ArgumentParser(description="Tune Wheat599 Env4 with fixed 95% PCA.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--original-split", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tune(args.data_dir, args.original_split, args.result_dir, args.threads,
         trial_budget=TRIAL_BUDGET, startup_trials=STARTUP_TRIALS, tuned_parameters=TUNED_PARAMETERS)


if __name__ == "__main__":
    main()
