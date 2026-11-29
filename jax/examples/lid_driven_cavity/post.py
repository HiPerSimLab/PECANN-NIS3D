#!/usr/bin/env python
# coding: utf-8
"""One-time post-processing, run AFTER training finishes.

Everything that was stripped from the timed loop happens here exactly once:
accuracy scoring against the Erturk benchmark, the field/verification figures,
and the CAPU metric plots. Kept out of main.py so nothing but compute is inside
the measured interval.

    python post.py                 # trials 1-5 of the default point set (those that have run)
    python post.py 20000 256 1     # one run: interior points, points per edge, trial
"""

from nis3d_jax.io_utils import enable_x64
enable_x64()

import functools
import os
import sys

import numpy as np
import jax.numpy as jnp

from config import Config
from core.trainer import Trainer
from nis3d_jax.io_utils import load_checkpoint, ensure_dirs
from tags import run_tag
from diagnostics.eval_accuracy import erturk_norms
from viz import contour_vel_mag, plot_horiz_vel, plot_vert_vel, plot_update, plot_points

RUNS = [(Config().n_dom, Config().n_bc, trial) for trial in range(1, 6)]


def post_one(n_dom, n_bc, trial=1):
    cfg = Config(); cfg.n_dom, cfg.n_bc = n_dom, n_bc
    ensure_dirs(cfg)
    tag = run_tag(n_dom, n_bc, trial)
    ck = os.path.join(cfg.model_dir, f"{cfg.make_method_name()}_{tag}.pkl")
    if not os.path.isfile(ck):
        print(f"[skip] no checkpoint for {tag}"); return None

    model = Trainer(cfg).build_model()
    variables = load_checkpoint(ck)
    predict = functools.partial(model.apply, variables)


    r = erturk_norms(lambda XY: model.apply(variables, jnp.asarray(XY, jnp.float64)),
                     re_col=2)
    # viz composes "{name}_{tag}_{plot}.png"; name must NOT already
    # contain the tag or it appears twice.
    name = cfg.make_method_name()
    contour_vel_mag(predict, tag, name, cfg.pic_dir)
    plot_horiz_vel(predict, tag, name, cfg.pic_dir)
    plot_vert_vel(predict, tag, name, cfg.pic_dir)
    plot_update(tag, name, cfg.out_dir, cfg.pic_dir)
    plot_points(tag, name, cfg.out_dir, cfg.pic_dir)

    print(f"{tag:<18} dom{n_dom:>6} bc{n_bc:>4}   "
          f"u rel_L2 {r['u(0.5,y)'][2]:.4e}   v rel_L2 {r['v(x,0.5)'][2]:.4e}")
    return (n_dom, n_bc, trial, *r["u(0.5,y)"], *r["v(x,0.5)"])


def timing_summary():
    """Steady-state ms/epoch per run, read from timings/."""
    print(f"\n{'run':<22}{'ms/epoch (last 20%)':>22}"
          f"{'it/epoch':>10}{'fev/epoch':>11}{'total_s':>10}")
    rows = []
    for n_dom, n_bc, trial in RUNS:
        tag = run_tag(n_dom, n_bc, trial)
        p = f"timings/timing_{tag}.dat"
        if not os.path.isfile(p):
            print(f"{tag:<22}{'(no timing file)':>22}"); continue
        d = np.atleast_2d(np.loadtxt(p))
        if d.size == 0: continue
        tail = d[int(0.8 * len(d)):]
        print(f"{tag:<22}{tail[:,3].mean():>22.3f}"
              f"{tail[:,4].mean():>10.2f}{tail[:,5].mean():>11.2f}{d[-1,2]:>10.1f}")
        rows.append([n_dom, n_bc, trial, tail[:, 3].mean(), tail[:, 4].mean(),
                     tail[:, 5].mean(), d[-1, 2]])
    if rows:
        np.savetxt("timings/summary.dat", np.array(rows), fmt="%.6e",
                   header="n_dom n_bc trial ms_per_epoch it_per_epoch fev_per_epoch total_s")
    return rows


def main():
    if len(sys.argv) in (3, 4):
        post_one(*map(int, sys.argv[1:]))
    else:
        acc = [a for a in (post_one(*run) for run in RUNS) if a is not None]
        if acc:
            np.savetxt("logs/accuracy_summary.dat", np.array(acc), fmt="%.6e",
                       header="n_dom n_bc trial u_rmse u_linf u_relL2 v_rmse v_linf v_relL2")
    timing_summary()


if __name__ == "__main__":
    main()
