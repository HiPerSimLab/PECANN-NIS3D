"""Beltrami diagnostics: relative L2 errors against the exact solution (Table 4, Fig. 13) and figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from problem import exact

# paper-like look: serif text, Computer Modern math (same as the other examples)
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9}
COMPONENTS = ("u", "v", "w", "p")

# loss groups drawn in the history: (label, color, linestyle, marker, constraint names summed)
GROUPS = [(r"$\mathcal{C}_M$", "g", ":", "s", ["div"]),
          (r"$\mathcal{C}_F$", "r", "-.", "^", ["mom_u", "mom_v", "mom_w"]),
          (r"$\mathcal{C}_B$", "b", "--", "<", ["u_bc", "v_bc", "w_bc", "p_bc"]),
          (r"$\mathcal{C}_I$", "m", ":", ">", ["u_ic", "v_ic", "w_ic", "p_ic"])]


def predict(model, X, batch=2 ** 18):
    """Network output at the space-time points X (N, 4) -> tensor (N, 4) = [u, v, w, p] on the CPU."""
    p = next(model.parameters())
    out = []
    with torch.no_grad():
        for B in torch.split(X.to(p.device, p.dtype), batch):
            out.append(model(*(B[:, k:k + 1] for k in range(4))).cpu())
    return torch.cat(out)


def errors(model, cfg):
    """Relative L2 errors of u, v, w, p on the n_grid^3 grid at n_times instants -> times (T,), E (T, 4).
    Table 4 is the temporal mean E.mean(axis=0)."""
    lo, hi = cfg.domain
    axes = [torch.linspace(lo[k], hi[k], cfg.n_grid) for k in range(3)]
    x, y, z = (c.reshape(-1, 1) for c in torch.meshgrid(*axes, indexing="ij"))
    times = np.linspace(lo[3], hi[3], cfg.n_times)
    E = np.zeros((cfg.n_times, 4))
    for i, t in enumerate(times):
        tt = torch.full_like(x, t)
        pred = predict(model, torch.cat([x, y, z, tt], dim=1))
        ex = torch.cat(exact(x, y, z, tt, cfg.a, cfg.d), dim=1)
        E[i] = ((pred - ex).norm(dim=0) / ex.norm(dim=0)).numpy()
    return times, E


def plot_errors(times, E, path):
    """Relative L2 error against time (Fig. 13). E: (T, 4) for one trial, or (n_trials, T, 4) for the
    mean with a +-1 std band."""
    E = np.asarray(E)
    E = E[None] if E.ndim == 2 else E
    mean, std = E.mean(axis=0), E.std(axis=0)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        for k, (c, col, m) in enumerate(zip(COMPONENTS, ("b", "r", "g", "k"), ("o", "^", "s", "D"))):
            ax.semilogy(times, mean[:, k], color=col, marker=m, ms=4, lw=1.0, label=rf"$E_r(\hat{{{c}}}, {c})$")
            if len(E) > 1:
                ax.fill_between(times, mean[:, k] - std[:, k], mean[:, k] + std[:, k], color=col, alpha=0.2, lw=0)
        ax.set(xlabel="$t$", ylabel=r"Relative $\ell_2$ error")
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_slice(model, cfg, path, n=201):
    """Exact u, v, w, p at t = t_max on the plane z = 0 (top row) and the absolute error (bottom row), Fig. 14."""
    lo, hi = cfg.domain
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    P = torch.as_tensor(np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size), np.full(X.size, hi[3])]))
    pred = predict(model, P).numpy()
    ex = torch.cat(exact(*(P[:, k:k + 1] for k in range(4)), cfg.a, cfg.d), dim=1).numpy()
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey=True)
        for k, c in enumerate(COMPONENTS):
            for row, (F, title) in enumerate(((ex[:, k], f"${c}$"),
                                              (np.abs(pred[:, k] - ex[:, k]), rf"$|\hat{{{c}}} - {c}|$"))):
                ax = axs[row, k]
                cs = ax.contourf(X, Y, F.reshape(n, n), 64, cmap="jet")
                fig.colorbar(cs, ax=ax, shrink=0.85, format="%.1e" if row else None)
                ax.set_title(title)
                ax.set_aspect("equal")
            axs[1, k].set_xlabel("$x$")
        for row in range(2):
            axs[row, 0].set_ylabel("$y$")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def read_log(logs_dir, trial, name):
    """logs/<trial>_<name>.dat -> (epochs (N,), values (N, k))."""
    d = np.loadtxt(Path(logs_dir) / f"{trial}_{name}.dat", ndmin=2)
    return d[:, 0], d[:, 1:]


def plot_history(cfg, logs_dir, trial, path):
    """Objective and the summed constraint groups of Eq. (23) over the epochs; dashed line: Adam -> L-BFGS."""
    epoch, J = read_log(logs_dir, trial, "object")
    _, C = read_log(logs_dir, trial, "constr")
    names = list(cfg.eta)                                 # constr.dat columns follow cfg.eta
    every = max(1, len(epoch) // 5)
    style = dict(lw=1.0, ms=4, markevery=every)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        ax.semilogy(epoch, J[:, 0], color="k", ls="-", marker="o", label=r"$\mathcal{J}$", **style)
        for label, c, ls, m, group in GROUPS:
            ax.semilogy(epoch, C[:, [names.index(n) for n in group]].sum(axis=1),
                        color=c, ls=ls, marker=m, label=label, **style)
        if cfg.lbfgs_start_epoch:
            ax.axvline(cfg.lbfgs_start_epoch, color="0.6", lw=0.8, ls="--")
        ax.set(xlabel="Epochs", ylabel="Losses")
        ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                  columnspacing=1.0, handlelength=2.0)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def draw_all(model, cfg, trial, logs_dir, pic_dir, err=None):
    """Every figure of one trial into pic_dir: <trial>_errors, _slice, _history.png. err: (times, E) if
    already computed. Returns (times, E)."""
    pic = Path(pic_dir)
    times, E = err if err is not None else errors(model, cfg)
    plot_errors(times, E, pic / f"{trial}_errors.png")
    plot_slice(model, cfg, pic / f"{trial}_slice.png")
    plot_history(cfg, logs_dir, trial, pic / f"{trial}_history.png")
    return times, E


class Monitor:
    """FlowSolver hook: every disp2 epochs append the Table 4 errors (temporal means) to logs/<trial>_errors.dat
    (columns: epoch, u, v, w, p); all figures at the last epoch and, with cfg.plot_every, every plot_every epochs."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, model, trial, epoch, run_dir):
        run_dir = Path(run_dir)
        times, E = errors(model, self.cfg)
        m = E.mean(axis=0)
        with open(run_dir / "logs" / f"{trial}_errors.dat", "a") as f:
            f.write(f"{epoch:.6e} " + " ".join(f"{v:.6e}" for v in m) + "\n")
        print(f"  [epoch {epoch}] rel L2  u {m[0]:.3e}  v {m[1]:.3e}  w {m[2]:.3e}  p {m[3]:.3e}", flush=True)
        every = self.cfg.plot_every
        if epoch >= self.cfg.epochs or (every and epoch % every == 0):
            draw_all(model, self.cfg, trial, run_dir / "logs", run_dir / "pic", err=(times, E))
