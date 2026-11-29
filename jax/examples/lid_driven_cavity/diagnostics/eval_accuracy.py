#!/usr/bin/env python
# coding: utf-8
"""Accuracy of a trained JAX checkpoint vs the Erturk et al. (2005) benchmark.

Mirrors the torch ``diagnostics/eval_accuracy.py`` so the two ports are scored
by exactly the same metric on exactly the same points.

    python diagnostics/eval_accuracy.py [checkpoint.pkl]

Note: the Erturk points are non-uniform (clustered near the walls), so these
norms are a *comparative* score on fixed points, not a quadrature-weighted
field error.
"""

import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.dirname(HERE)
sys.path.insert(0, CASE)

from nis3d_jax.io_utils import enable_x64
enable_x64()

import numpy as np
import jax.numpy as jnp

from config import Config
from nis3d_jax.networks import NavierStokesNet, stats
from nis3d_jax.io_utils import load_checkpoint


def build_model(cfg: Config) -> NavierStokesNet:
    cs = stats(cfg.domain)
    return NavierStokesNet(
        layers=cfg.net_layers(),
        fourier_features=cfg.fourier_features,
        sigma=cfg.sigma,
        mean=tuple(cs[0, :].tolist()),
        stdev=tuple(cs[1, :].tolist()),
    )


def err_norms(pred, ref):
    pred, ref = np.asarray(pred).reshape(-1), np.asarray(ref).reshape(-1)
    return (float(np.sqrt(np.mean((pred - ref) ** 2))),
            float(np.max(np.abs(pred - ref))),
            float(np.linalg.norm(pred - ref) / np.linalg.norm(ref)))


def erturk_norms(predict, re_col: int = 2) -> dict:
    """Score an in-memory model. `predict` maps (N,2) -> (N,3).

    Used by the CLI below and by post.py; the trainer's centreline log uses the
    same points and columns.
    """
    du = np.loadtxt(os.path.join(HERE, "erturku.txt"))
    y_b, u_b = du[:, 0:1], du[:, re_col:re_col + 1]
    dv = np.loadtxt(os.path.join(HERE, "erturkv.txt"))
    x_b, v_b = dv[:, 0:1], dv[:, re_col:re_col + 1]
    u_pred = np.asarray(predict(np.concatenate([np.full_like(y_b, 0.5), y_b], 1)))[:, 0:1]
    v_pred = np.asarray(predict(np.concatenate([x_b, np.full_like(x_b, 0.5)], 1)))[:, 1:2]
    return {"u(0.5,y)": err_norms(u_pred, u_b), "v(x,0.5)": err_norms(v_pred, v_b)}


def evaluate(ckpt: str, re_col: int = 2) -> dict:
    cfg = Config()
    model = build_model(cfg)
    variables = load_checkpoint(ckpt)

    return erturk_norms(
        lambda XY: model.apply(variables, jnp.asarray(XY, dtype=jnp.float64)), re_col)


def main():
    cfg = Config()
    default_ckpt = os.path.join(cfg.model_dir, f"{cfg.make_method_name()}_dom{cfg.n_dom}_bc{cfg.n_bc}.pkl")

    ap = argparse.ArgumentParser(description="Erturk centerline accuracy of a checkpoint.")
    ap.add_argument("checkpoint", nargs="?", default=default_ckpt,
                    help=f"pickled Flax variables (default: {default_ckpt})")
    ap.add_argument("--re-col", type=int, default=2,
                    help="benchmark column for the Reynolds number (default 2 = Re2500)")
    args = ap.parse_args()

    if not os.path.isfile(args.checkpoint):
        sys.exit(f"checkpoint not found: {args.checkpoint}")

    res = evaluate(args.checkpoint, re_col=args.re_col)
    print(f"checkpoint: {args.checkpoint}")
    print(f"benchmark : Erturk et al. (2005), column {args.re_col}")
    print(f"{'profile':<10} {'RMSE':>11} {'Linf':>11} {'rel_L2':>11}")
    for name, (rmse, linf, rel) in res.items():
        print(f"{name:<10} {rmse:>11.3e} {linf:>11.3e} {rel:>11.3e}")


if __name__ == "__main__":
    main()
