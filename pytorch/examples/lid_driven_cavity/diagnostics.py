"""Lid-driven cavity diagnostics: centerline accuracy vs Erturk et al. (2005) and figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import ERTURK_COLUMNS

DATA = Path(__file__).resolve().parent / "reference_data"

# paper-like look: serif text, Computer Modern math
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9}

# loss terms as in Fig. 5: name -> (label, color, linestyle, marker)
TERMS = {"objective": (r"$\mathcal{J}$", "k", "-", "o"),
         "u_bc": (r"$\mathcal{C}_{B,u}$", "b", ":", "s"),
         "v_bc": (r"$\mathcal{C}_{B,v}$", "b", "-.", "^"),
         "p_anchor": (r"$\mathcal{C}_p$", "b", "--", "<"),
         "div": (r"$\mathcal{C}_M$", "g", ":", "s"),
         "mom_u": (r"$\mathcal{C}_{F,u}$", "r", ":", "^"),
         "mom_v": (r"$\mathcal{C}_{F,v}$", "r", "-.", "^")}


def erturk(component, Re):
    """Erturk et al. (2005) centerline data: (y, u(0.5, y)) for "u", (x, v(x, 0.5)) for "v"."""
    d = np.loadtxt(DATA / f"erturk_{component}.dat")
    return d[:, 0], d[:, ERTURK_COLUMNS[Re]]


def predict(model, x, y):
    """Network output at the points (x, y) (1-D arrays) -> numpy (N, 3) = [u, v, p]."""
    p = next(model.parameters())
    X = torch.as_tensor(np.column_stack([x, y]), dtype=p.dtype, device=p.device)
    with torch.no_grad():
        return model(X[:, 0:1], X[:, 1:2]).cpu().numpy()


def predict_grid(model, n=256):
    """u, v, p on an n x n uniform grid of the unit square -> X, Y, U, V, P, each (n, n)."""
    g = np.linspace(0, 1, n)
    X, Y = np.meshgrid(g, g)
    out = predict(model, X.ravel(), Y.ravel())
    return (X, Y) + tuple(out[:, k].reshape(n, n) for k in range(3))


def error_norms(pred, ref):
    pred, ref = np.ravel(pred), np.ravel(ref)
    return (float(np.sqrt(np.mean((pred - ref) ** 2))), float(np.max(np.abs(pred - ref))),
            float(np.linalg.norm(pred - ref) / np.linalg.norm(ref)))


def erturk_errors(model, Re):
    """(rmse, linf, rel_l2) of u(0.5, y) and of v(x, 0.5) at the Erturk points (non-uniform,
    clustered at the walls: a comparative score, not a field error)."""
    y, u_ref = erturk("u", Re)
    x, v_ref = erturk("v", Re)
    u = predict(model, np.full_like(y, 0.5), y)[:, 0]
    v = predict(model, x, np.full_like(x, 0.5))[:, 1]
    return error_norms(u, u_ref), error_norms(v, v_ref)


def plot_fields(model, path, n=256):
    """Velocity magnitude with streamlines (Fig. 4a)."""
    X, Y, U, V, _ = predict_grid(model, n)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.pcolormesh(X, Y, np.hypot(U, V), cmap=matplotlib.colormaps["RdBu"].reversed(),
                           shading="gouraud", vmin=0, vmax=1)
        ax.streamplot(X, Y, U, V, density=2.0, arrowsize=0.5, color="w", linewidth=0.5)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_pressure(model, path, n=256):
    """Pressure field (Fig. 4b), anchored at p(0.5, 0.5) = 0."""
    X, Y, _, _, P = predict_grid(model, n)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.pcolormesh(X, Y, P, cmap="jet", shading="gouraud")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_centerlines(model, Re, path, n=256):
    """u(0.5, y) and v(x, 0.5) against Erturk et al. (2005)."""
    s = np.linspace(0, 1, n)
    u = predict(model, np.full_like(s, 0.5), s)[:, 0]
    v = predict(model, s, np.full_like(s, 0.5))[:, 1]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
        ax[0].plot(u, s, "m", lw=1, label="PECANN")
        ax[1].plot(s, v, "m", lw=1, label="PECANN")
        if Re in ERTURK_COLUMNS:
            (yb, ub), (xb, vb) = erturk("u", Re), erturk("v", Re)
            ax[0].plot(ub, yb, "xk", ms=4, label="Erturk et al.")
            ax[1].plot(xb, vb, "xk", ms=4, label="Erturk et al.")
        ax[0].set(xlabel="$u(0.5, y)$", ylabel="$y$")
        ax[1].set(xlabel="$x$", ylabel="$v(x, 0.5)$")
        ax[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def read_log(logs_dir, trial, name):
    """logs/<trial>_<name>.dat -> (epochs (N,), values (N, k))."""
    d = np.loadtxt(Path(logs_dir) / f"{trial}_{name}.dat", ndmin=2)
    return d[:, 0], d[:, 1:]


def plot_history(cfg, logs_dir, trial, path):
    """Training history (Fig. 5): (a) entropy viscosity nu_a, (b) objective and constraint losses.
    Panel (a) is left out when cfg.viscosity == "none"."""
    epoch, J = read_log(logs_dir, trial, "object")
    _, C = read_log(logs_dir, trial, "constr")
    every = max(1, len(epoch) // 5)                      # markers: about five per curve
    style = dict(lw=1.0, ms=4, markevery=every)
    with_av = cfg.viscosity != "none"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 1 + with_av, figsize=(3.4 * (1 + with_av), 2.8), squeeze=False)
        axes = axes[0]
        if with_av:
            _, av = read_log(logs_dir, trial, "av")
            ax = axes[0]
            # after the cut-off nu_a = 0: clip so the curve drops off the bottom of the axis
            ax.semilogy(epoch, np.maximum(av[:, 0], 1e-30), color="lightcoral", marker="^", **style)
            if "cutoff_factor" in cfg.viscosity_params:
                ax.axhline(cfg.viscosity_params["cutoff_factor"] / cfg.Re, color="k", ls=":", lw=0.8)
            ax.set(xlabel="Epochs", ylabel=r"$\nu_a$", ylim=(1e-5, 1e-2))
        ax = axes[-1]
        label, c, ls, m = TERMS["objective"]
        if cfg.formulation == "baseline":
            label = r"$\mathcal{J}_0$"
        ax.semilogy(epoch, J[:, 0], color=c, ls=ls, marker=m, label=label, **style)
        for k, name in enumerate(cfg.eta):                # constr.dat columns follow cfg.eta
            label, c, ls, m = TERMS[name]
            ax.semilogy(epoch, C[:, k], color=c, ls=ls, marker=m, label=label, **style)
        ax.set(xlabel="Epochs", ylabel="Losses")
        ax.set_ylim(bottom=1e-12)                         # below: round-off noise of the boundary terms
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                  columnspacing=1.0, handlelength=2.5)
        for ax in axes:
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def draw_all(model, cfg, trial, logs_dir, pic_dir):
    """Every figure of one trial into pic_dir: <trial>_velocity, _pressure, _centerlines, _history.png."""
    pic = Path(pic_dir)
    plot_fields(model, pic / f"{trial}_velocity.png")
    plot_pressure(model, pic / f"{trial}_pressure.png")
    plot_centerlines(model, cfg.Re, pic / f"{trial}_centerlines.png")
    plot_history(cfg, logs_dir, trial, pic / f"{trial}_history.png")


class Monitor:
    """FlowSolver hook: every disp2 epochs append the Erturk errors to logs/<trial>_erturk.dat
    (columns: epoch, u rmse, u linf, u rel_l2, v rmse, v linf, v rel_l2); all figures at the last epoch
    and, with cfg.plot_every, every plot_every epochs."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, model, trial, epoch, run_dir):
        run_dir = Path(run_dir)
        if self.cfg.Re in ERTURK_COLUMNS:
            (ur, ul, urel), (vr, vl, vrel) = erturk_errors(model, self.cfg.Re)
            with open(run_dir / "logs" / f"{trial}_erturk.dat", "a") as f:
                f.write(f"{epoch:.6e} {ur:.6e} {ul:.6e} {urel:.6e} {vr:.6e} {vl:.6e} {vrel:.6e}\n")
            print(f"  [epoch {epoch}] Erturk rel_L2  u {urel:.4e}  v {vrel:.4e}", flush=True)
        every = self.cfg.plot_every
        if epoch >= self.cfg.epochs or (every and epoch % every == 0):
            draw_all(model, self.cfg, trial, run_dir / "logs", run_dir / "pic")
