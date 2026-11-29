"""Lid-driven cavity at Re = 2500 in JAX, one trial per call.

    python main.py --trial 1       # 20000 interior points and 256 per edge, 1e5 epochs
    sbatch run.slurm               # trials 1-5

Each trial has its own network initialisation and interior points. It trains with core.trainer (timings/,
diag/, logs/) and is then post-processed once, outside every timed interval (post.py: accuracy against
Erturk et al. and the figures). File names carry the point set and the trial, e.g. dom20000_bc256_t2
(trial 1 has no suffix).
"""
from nis3d_jax.io_utils import enable_x64
enable_x64()

import argparse
import os
import sys

from config import Config
from core import Trainer
from nis3d_jax.io_utils import ensure_dirs, default_device
from tags import run_tag


def main():
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", type=int, required=True, help="trial number, e.g. $SLURM_ARRAY_TASK_ID")
    p.add_argument("--n_interior", type=int, default=d.n_dom, help="interior points")
    p.add_argument("--n_per_edge", type=int, default=d.n_bc, help="boundary points per edge")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--overwrite", action="store_true", help="replace the files of an earlier run")
    args = p.parse_args()

    tag = run_tag(args.n_interior, args.n_per_edge, args.trial)
    if os.path.exists(f"timings/timing_{tag}.dat") and not args.overwrite:
        sys.exit(f"{tag} has already been run (use --overwrite to replace it)")

    cfg = Config(n_dom=args.n_interior, n_bc=args.n_per_edge, epochs=args.epochs)
    ensure_dirs(cfg)
    print(f"device {default_device()}   {tag}   epochs {cfg.epochs}", flush=True)
    Trainer(cfg).run_trial(args.trial)

    import post
    post.post_one(cfg.n_dom, cfg.n_bc, args.trial)


if __name__ == "__main__":
    main()
