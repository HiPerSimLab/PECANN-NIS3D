"""Train one trial of the lid-driven cavity.

    python main.py --trial 1                       # paper setup, Re = 2500 -> runs/re2500_pp_fourier_adaptive_t1/
    python main.py --trial 1 --Re 7500             # App. B
    python main.py --trial 1 --formulation baseline --fourier False --viscosity linear   # ablation arm
"""
import argparse
from pathlib import Path

import torch

from nis3d.io_utils import make_run_dir, write_manifest
from nis3d.solver import FlowSolver

from config import Config
from diagnostics import Monitor
from problem import LidDrivenCavity

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=int, required=True, help="trial number (seed offset), e.g. $SLURM_ARRAY_TASK_ID")
    parser.add_argument("--run-name", default=None, help="folder under runs/ (default: built from the settings)")
    parser.add_argument("--overwrite", action="store_true", help="reuse an existing run folder")
    Config.add_arguments(parser)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    cfg = Config.from_args(args)
    run_name = args.run_name or cfg.run_name(args.trial)
    run_dir = make_run_dir(HERE / "runs", run_name, overwrite=args.overwrite)
    write_manifest(run_dir, cfg, run_name=run_name, trial=args.trial)
    print(f"run folder: {run_dir}", flush=True)

    FlowSolver(LidDrivenCavity(cfg), cfg, run_dir, monitor=Monitor(cfg)).run_trial(args.trial)


if __name__ == "__main__":
    main()
