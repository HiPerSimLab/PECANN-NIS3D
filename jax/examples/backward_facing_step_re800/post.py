"""Figures of one trial from its run folder, without training (main.py calls it at the end).

    python post.py runs/L15_mdot_pgrad_t1          # into the run's pic/

Draws the streamlines (Fig. 10), the loss history and the keypoints x1, x2, x3 against epochs (Fig. 11),
and the u, v profiles at x = 3, 7, L_out against Gartling (Fig. 12 layout); prints the final keypoints.
"""
from nis3d_jax.io_utils import enable_x64
enable_x64()

import argparse
import functools
import json
import os

from config import Config
from core import Trainer
from diagnostics import reattachment_points
from nis3d_jax.io_utils import load_checkpoint
from viz import plot_update, plot_streamlines, plot_keypoints, plot_profile_overlay


def load_config(run):
    """The run's own settings (config.json written by main.py) and its folders."""
    with open(os.path.join(run, "config.json")) as fh:
        cfg = Config(**json.load(fh))
    cfg.out_dir = cfg.model_dir = os.path.join(run, "logs")
    cfg.pic_dir = os.path.join(run, "pic")
    return cfg


def post_one(run):
    cfg = load_config(run)
    name, logs, pic = cfg.make_method_name(), cfg.out_dir, cfg.pic_dir
    model = Trainer(cfg).build_model()
    variables = load_checkpoint(os.path.join(cfg.model_dir, f"{name}_1.pkl"))
    predict = functools.partial(model.apply, variables)

    r = reattachment_points(model, variables, cfg)
    plot_update(1, name, logs, pic, labels=cfg.constraint_names)
    plot_keypoints(1, name, logs, pic)
    plot_streamlines(predict, 1, name, pic, cfg, reattach=r)
    plot_profile_overlay(predict, 1, name, pic, cfg)

    fmt = lambda x: "not found" if x is None else f"{x:.4f}"
    print(f"{os.path.basename(os.path.normpath(run))}: x1 {fmt(r['x1'])}  x2 {fmt(r['x2'])}  "
          f"x3 {fmt(r['x3'])}   figures in {pic}/", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="run folder, e.g. runs/L15_mdot_pgrad_t1")
    post_one(p.parse_args().run_dir)


if __name__ == "__main__":
    main()
