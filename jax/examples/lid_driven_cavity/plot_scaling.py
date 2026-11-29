"""Fig. C.23 for the JAX runs of this folder: (a) cumulative wall-clock time against epochs, (b) relative
L2 error of u on the vertical centreline against Erturk et al. (2005), E_r(u), against epochs, and (c) the
final centreline profiles u(0.5, y).

    python plot_scaling.py          # after main.py (or the three array tasks) -> pic/scaling.png

Reads timings/timing_<tag>.dat, diag/accuracy_<tag>.dat and the final checkpoints logs/<name>_<tag>.pkl
of the point sets in main.CONFIGS; a point set that has not run yet is skipped.
"""
from nis3d_jax.io_utils import enable_x64
enable_x64()

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp

from config import Config
from core.trainer import Trainer
from main import CONFIGS
from tags import run_tag
from nis3d_jax.io_utils import load_checkpoint

COLORS = ("tab:blue", "tab:orange", "tab:green")


def centreline(n_dom, n_bc, y):
    """u(0.5, y) of the final checkpoint of one point set, or None if it has none yet."""
    cfg = Config()
    cfg.n_dom, cfg.n_bc = n_dom, n_bc
    ckpt = os.path.join(cfg.model_dir, f"{cfg.make_method_name()}_{run_tag(n_dom, n_bc)}.pkl")
    if not os.path.isfile(ckpt):
        return None
    model = Trainer(cfg).build_model()
    XY = jnp.asarray(np.column_stack([np.full_like(y, 0.5), y]))
    return np.asarray(model.apply(load_checkpoint(ckpt), XY))[:, 0]


def main():
    y = np.linspace(0.0, 1.0, 201)
    erturk = np.loadtxt("diagnostics/erturku.txt")          # column 0: y, column 2: u at Re = 2500
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.6))
    print(f"{'point set':<16}{'epochs':>8}{'hours':>8}{'E_r(u)':>11}")
    for (n_dom, n_bc), color in zip(CONFIGS, COLORS):
        tag = run_tag(n_dom, n_bc)
        label = rf"$N_U$ = {n_dom}, $N_D$ = 4 $\times$ {n_bc}"
        t_file, a_file = f"timings/timing_{tag}.dat", f"diag/accuracy_{tag}.dat"
        if not (os.path.isfile(t_file) and os.path.isfile(a_file)):
            print(f"{tag:<16}  not run yet, skipped")
            continue
        t = np.loadtxt(t_file, ndmin=2)          # epoch  interval_s  cum_s  ms_per_epoch  it  fev
        a = np.loadtxt(a_file, ndmin=2)          # epoch  rel_l2_u  rel_l2_v  cum_s
        a1.plot(t[:, 0], t[:, 2] / 3600.0, color=color, label=label)
        a2.semilogy(a[:, 0], a[:, 1], color=color, label=label)
        u = centreline(n_dom, n_bc, y)
        if u is not None:
            a3.plot(u, y, color=color, label=label)
        print(f"{tag:<16}{int(t[-1, 0]):>8}{t[-1, 2] / 3600.0:>8.2f}{a[-1, 1]:>11.3e}")
    a3.plot(erturk[:, 2], erturk[:, 0], "xk", ms=4, label="Erturk et al.")
    a1.set(xlabel="Epochs", ylabel="Cumulative wall-clock time (h)")
    a2.set(xlabel="Epochs", ylabel=r"$E_r(u, \hat{u})$")
    a3.set(xlabel=r"$u(0.5, y)$", ylabel="$y$")
    for ax in (a1, a2, a3):
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs("pic", exist_ok=True)
    fig.savefig("pic/scaling.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure: pic/scaling.png")


if __name__ == "__main__":
    main()
