"""Backward-facing step at Re = 800 (Sec. 3.3), one trial per call.

    python main.py --trial 1                       # Table 3 setup        -> runs/L15_mdot_pgrad_t1/
    python main.py --trial 1 --outlet_mode full    # Fig. 12, third column -> runs/L15_full_t1/
    python main.py --trial 1 --L_out 8 --n_dom_l 32000 --n_bc_side 1092
                                                   # Fig. 12, first two columns -> runs/L8_mdot_pgrad_t1/
    sbatch run.slurm                               # trials 1-5 of the Table 3 setup

The trial number is the random seed: it fixes the network initialisation and the interior points. Each run
folder holds config.json, logs/ (per-epoch logs, keypoints, points, final checkpoint) and pic/; post.py draws
the figures once training has finished.
"""
from nis3d_jax.io_utils import enable_x64
enable_x64()

import argparse
import json
import os
import shutil
import sys

from config import Config, OUTLET_MODES
from core import Trainer
from nis3d_jax.io_utils import default_device

HERE = os.path.dirname(os.path.abspath(__file__))
OPTIONS = ("L_out", "outlet_mode", "n_dom_l", "n_bc_side", "epochs")     # the settings main.py can change


def main():
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 1)),
                   help="trial number = random seed (default: the Slurm array index, else 1)")
    p.add_argument("--outlet_mode", default=d.outlet_mode, choices=OUTLET_MODES)
    p.add_argument("--L_out", type=float, default=d.L_out)
    p.add_argument("--n_dom_l", type=int, default=d.n_dom_l, help="interior points")
    p.add_argument("--n_bc_side", type=int, default=d.n_bc_side, help="points per wall")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--overwrite", action="store_true", help="delete an existing run folder first")
    args = p.parse_args()

    settings = {k: getattr(args, k) for k in OPTIONS}
    cfg = Config(**settings, seed=args.trial)
    run = os.path.join(HERE, "runs", f"L{cfg.L_out:g}_{cfg.outlet_mode}_t{args.trial}")
    if os.path.exists(run):
        if not args.overwrite:
            sys.exit(f"{run} already exists (use --overwrite to replace it)")
        shutil.rmtree(run)
    cfg.out_dir = cfg.model_dir = os.path.join(run, "logs")
    cfg.pic_dir = os.path.join(run, "pic")
    os.makedirs(run)
    with open(os.path.join(run, "config.json"), "w") as fh:
        json.dump({**settings, "seed": args.trial}, fh, indent=2)

    print(f"device {default_device()}   trial {args.trial}   run folder {run}", flush=True)
    # The seed carries the trial; the trial index inside the PRNG key stays 1, as in the paper runs.
    Trainer(cfg).run_trial(1)

    import post
    post.post_one(run)


if __name__ == "__main__":
    main()
