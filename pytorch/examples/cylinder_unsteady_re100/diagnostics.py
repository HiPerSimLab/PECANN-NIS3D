"""Unsteady cylinder diagnostics: drag and lift coefficients after every time step, peak lift and shedding
period (Sec. 3.5, Fig. 16), and figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nis3d.navier_stokes import grad

# paper-like look: serif text, Computer Modern math (same as the other examples)
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9}


# ---------------------------------------------------------------- forces (same as the Re 40 example)
def wall_quantities(model, D, theta):
    """Pressure p and normal derivative of the tangential velocity d(u_t)/dn on the cylinder surface.
    theta (radians, 1-D array) is measured from the front stagnation point over the upper side:
    x = -R cos(theta), y = R sin(theta); outward normal n = (-cos, sin); tangent t = (sin, cos)."""
    par = next(model.parameters())
    th = torch.as_tensor(theta, dtype=par.dtype, device=par.device).reshape(-1, 1)
    s, c = torch.sin(th), torch.cos(th)
    x = (-0.5 * D * c).requires_grad_(True)
    y = (0.5 * D * s).requires_grad_(True)
    with torch.enable_grad():
        out = model(x, y)
        u_t = out[:, 0:1] * s + out[:, 1:2] * c
        dut_dn = -c * grad(u_t, x) + s * grad(u_t, y)
    return out[:, 2].detach().cpu().numpy(), dut_dn.detach().cpu().numpy().ravel()


def force_coefficients(model, D, nu, n=8192):
    """(C_D, C_L) per unit span: pressure + wall shear integrated around the cylinder (periodic trapezoidal
    rule on n points), scaled by 0.5 rho U^2 D with rho = U = 1."""
    theta = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    p, dut_dn = wall_quantities(model, D, theta)
    tau = nu * dut_dn                                   # wall shear stress
    ds = 0.5 * D * (2 * np.pi / n)                      # arc length per point
    drag = np.sum(p * np.cos(theta) + tau * np.sin(theta)) * ds     # -p n_x + tau t_x
    lift = np.sum(-p * np.sin(theta) + tau * np.cos(theta)) * ds    # -p n_y + tau t_y
    return drag / (0.5 * D), lift / (0.5 * D)


def shedding(t, cl, n_periods=5):
    """Peak lift and shedding period over the last n_periods periods of the C_L(t) series, both from the
    sampled local maxima of C_L (the paper's rule).
    Peak: mean +- std of the last n_periods maxima. Period T: median of the last n_periods spacings between
    them (a multiple of dt: at dt = 0.25 the spacings alternate between 5.75 and 6.00).
    St = D / (U T) with D = U = 1. Returns (peak, peak_std, T, St); nans if fewer than n_periods + 1 peaks."""
    t, cl = np.asarray(t), np.asarray(cl)
    i = np.flatnonzero((cl[1:-1] > cl[:-2]) & (cl[1:-1] >= cl[2:])) + 1
    if len(i) < n_periods + 1:
        return (float("nan"),) * 4
    peaks = cl[i][-n_periods:]
    T = np.median(np.diff(t[i])[-n_periods:])
    return float(peaks.mean()), float(peaks.std()), float(T), float(1.0 / T)


# ---------------------------------------------------------------- logs
def read_forces(logs_dir):
    """logs/forces.dat -> t, C_D, C_L (1-D arrays)."""
    d = np.loadtxt(Path(logs_dir) / "forces.dat", ndmin=2)
    return d[:, 0], d[:, 1], d[:, 2]


def step_summary(logs_dir):
    """Per time step: t, epochs used, max constraint at the last epoch (from logs/t<t>_constr.dat)."""
    rows = []
    for f in sorted(Path(logs_dir).glob("t*_constr.dat"), key=lambda p: float(p.name[1:].split("_")[0])):
        d = np.loadtxt(f, ndmin=2)
        rows.append((float(f.name[1:].split("_")[0]), d[-1, 0], d[-1, 1:].max()))
    return np.array(rows)


# ---------------------------------------------------------------- figures
def plot_vorticity(model, cfg, t, path, h=0.04, vmax=2.0):
    """Vorticity omega_z = dv/dx - du/dy at time t on a uniform grid of spacing h * D over the domain."""
    (x0, y0), (x1, y1) = cfg.domain
    X, Y = np.meshgrid(np.arange(x0, x1 + 1e-9, h * cfg.D), np.arange(y0, y1 + 1e-9, h * cfg.D))
    par = next(model.parameters())
    x = torch.as_tensor(X.reshape(-1, 1), dtype=par.dtype, device=par.device).requires_grad_(True)
    y = torch.as_tensor(Y.reshape(-1, 1), dtype=par.dtype, device=par.device).requires_grad_(True)
    with torch.enable_grad():
        out = model(x, y)
        w = grad(out[:, 1:2], x) - grad(out[:, 0:1], y)
    W = w.detach().cpu().numpy().reshape(X.shape)
    W = np.where(X ** 2 + Y ** 2 < (0.5 * cfg.D) ** 2, 0.0, W)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        im = ax.contourf(X, Y, np.clip(W, -vmax, vmax), np.linspace(-vmax, vmax, 41), cmap="RdBu_r")
        ax.add_patch(plt.Circle((0, 0), 0.5 * cfg.D, fc="grey"))
        fig.colorbar(im, ax=ax, shrink=0.8, label=r"$\omega_z$", ticks=np.linspace(-vmax, vmax, 5))
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal", title=f"$t = {t:.2f}$")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_forces(cfg, t, cd, cl, path, cd_from=5.0):
    """C_D and C_L against time (Fig. 16); dashed lines: network switches in cfg.network_schedule.
    The C_D axis is scaled to t >= cd_from, so the impulsive-start spike (C_D ~ 12 at t = 0.5) runs off the
    top instead of flattening the rest of the curve."""
    t, cd, cl = np.asarray(t), np.asarray(cd), np.asarray(cl)
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 4.0), sharex=True)
        a1.plot(t, cd, "b-", lw=1.0)
        a2.plot(t, cl, "r-", lw=1.0)
        late = cd[t >= cd_from]
        if late.size > 1:
            pad = 0.1 * (late.max() - late.min()) + 1e-3
            a1.set_ylim(late.min() - pad, late.max() + pad)
        for ax in (a1, a2):
            for t_from, _, _ in cfg.network_schedule[1:]:
                ax.axvline(t_from, color="0.6", lw=0.8, ls="--")
        a1.set(ylabel="$C_D$")
        a2.set(xlabel="$t$", ylabel="$C_L$")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_steps(cfg, logs_dir, path):
    """Epochs used and the final max constraint per time step (shows where early stopping cut in)."""
    s = step_summary(logs_dir)
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 4.0), sharex=True)
        a1.plot(s[:, 0], s[:, 1], "k.", ms=3)
        a2.semilogy(s[:, 0], s[:, 2], "k.", ms=3)
        if cfg.early_stop:
            a2.axhline(cfg.early_stop, color="r", lw=0.8, ls="--")
        a1.set(ylabel="Epochs")
        a2.set(xlabel="$t$", ylabel="Max constraint")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def draw_all(model, cfg, t, logs_dir, pic_dir):
    """pic/vorticity_t<t>.png for this time level, and forces.png and steps.png for the whole march so far."""
    pic = Path(pic_dir)
    plot_vorticity(model, cfg, t, pic / f"vorticity_t{t:.2f}.png")
    tt, cd, cl = read_forces(logs_dir)
    plot_forces(cfg, tt, cd, cl, pic / "forces.png")
    plot_steps(cfg, logs_dir, pic / "steps.png")


class StepHook:
    """march() hook, after every time step: append (t, C_D, C_L) to logs/forces.dat and print them; every
    snapshot_every time units and at t_end, draw all figures."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, model, t, run_dir):
        c, run_dir = self.cfg, Path(run_dir)
        cd, cl = force_coefficients(model, c.D, 1.0 / c.Re)
        with open(run_dir / "logs" / "forces.dat", "a") as f:
            f.write(f"{t:.6e} {cd:.6e} {cl:.6e}\n")
        print(f"  [t = {t:.2f}] C_D {cd:.4f}  C_L {cl:+.4f}", flush=True)
        every = c.snapshot_every
        if t >= c.t_end - 1e-9 or (every and abs(t / every - round(t / every)) < 1e-9):
            draw_all(model, c, t, run_dir / "logs", run_dir / "pic")
