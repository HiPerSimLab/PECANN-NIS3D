"""Steady cylinder diagnostics: drag and lift coefficients, separation angle, wake length (Table 2) and figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from nis3d.navier_stokes import grad

# paper-like look: serif text, Computer Modern math (same as the cavity example)
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9}

# loss terms drawn in the history, as in Fig. 8: name -> (label, color, linestyle, marker).
# The Dirichlet, anchor and side terms are logged in logs/<trial>_constr.dat but not drawn (as in the paper).
TERMS = {"objective": (r"$\mathcal{J}$", "k", "-", "o"),
         "div": (r"$\mathcal{C}_M$", "g", ":", "s"),
         "mom_u": (r"$\mathcal{C}_{F,u}$", "r", ":", "^"),
         "mom_v": (r"$\mathcal{C}_{F,v}$", "r", "-.", "^"),
         "mass_flow": (r"$\mathcal{C}_{\dot m}$", "orange", ":", "s"),
         "dpdx_out": (r"$\mathcal{C}_{B,p_n}$", "m", "--", "<"),
         "dudx_out": (r"$\mathcal{C}_{B,u_n}$", "b", ":", "s"),
         "dvdx_out": (r"$\mathcal{C}_{B,v_n}$", "b", "-.", "^")}


def predict(model, x, y):
    """Network output at the points (x, y) (1-D arrays) -> numpy (N, 3) = [u, v, p]."""
    p = next(model.parameters())
    X = torch.as_tensor(np.column_stack([x, y]), dtype=p.dtype, device=p.device)
    with torch.no_grad():
        return model(X[:, 0:1], X[:, 1:2]).cpu().numpy()


def predict_grid(model, xlim, ylim, D, n=512):
    """u, v, p on an n x n uniform grid of xlim x ylim -> X, Y, U, V, P, each (n, n); u = v = 0 inside the
    cylinder (for the streamlines)."""
    X, Y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    out = predict(model, X.ravel(), Y.ravel())
    U, V, P = (out[:, k].reshape(n, n) for k in range(3))
    inside = X ** 2 + Y ** 2 < (0.5 * D) ** 2
    return X, Y, np.where(inside, 0.0, U), np.where(inside, 0.0, V), P


# ---------------------------------------------------------------- Table 2 quantities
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


def separation_angle(model, D, window=(90.0, 150.0), n=2048):
    """theta_s in degrees from the front stagnation point: where the wall shear on the upper side changes sign
    from + (attached) to - (reversed flow), linearly interpolated. nan if there is no sign change in window."""
    theta = np.radians(np.linspace(*window, n))
    _, tau = wall_quantities(model, D, theta)
    i = np.flatnonzero((tau[:-1] > 0) & (tau[1:] <= 0))
    if len(i) == 0:
        return float("nan")
    i = i[0]
    t = tau[i] / (tau[i] - tau[i + 1])
    return float(np.degrees(theta[i] + t * (theta[i + 1] - theta[i])))


def wake_length(model, D, tol=1e-3, x_end=4.0, n=5000):
    """L_w / D with the paper's rule (Table 2): on y = 0, sampled from the rear of the cylinder (x = D/2) to
    x_end * D, the first x >= D (half a diameter behind the cylinder) where |u(x, 0)| <= tol, measured from
    x = D/2. If a neighbor point brackets u = 0, the zero is interpolated instead. nan if |u| > tol everywhere.
    Note: coming from the bubble this stops where u = -tol, about 0.01 D before the zero crossing."""
    x = np.linspace(0.5 * D, x_end * D, n)
    u = predict(model, x, np.zeros_like(x))[:, 0]
    x, u = x[x >= D], u[x >= D]
    near = np.flatnonzero(np.abs(u) <= tol)
    if len(near) == 0:
        return float("nan")
    i = near[0]
    x_w = x[i]
    for j, k in ((i - 1, i), (i, i + 1)):               # a bracket of u = 0 behind or ahead of point i
        if 0 <= j and k < len(u) and u[j] * u[k] <= 0:
            x_w = x[j] + u[j] / (u[j] - u[k]) * (x[k] - x[j])
            break
    return float((x_w - 0.5 * D) / D)


def table2(model, cfg):
    """(C_D, C_L, theta_s [deg], L_w/D) of the current model."""
    cd, cl = force_coefficients(model, cfg.D, 1.0 / cfg.Re)
    return cd, cl, separation_angle(model, cfg.D), wake_length(model, cfg.D)


# ---------------------------------------------------------------- figures
def plot_fields(model, cfg, path, n=512):
    """Velocity magnitude with streamlines, plus a zoom of the near wake (Fig. 8, left)."""
    (x0, y0), (x1, y1) = cfg.domain
    D = cfg.D
    X, Y, U, V, _ = predict_grid(model, (x0, x1), (y0, y1), D, n)
    zx, zy = (-D, 3.5 * D), (-D, D)                     # zoom window: the recirculation region
    Xz, Yz, Uz, Vz, _ = predict_grid(model, zx, zy, D, n // 2)
    speed, speed_z = np.hypot(U, V), np.hypot(Uz, Vz)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 4))
        im = ax.pcolormesh(X, Y, speed, cmap="jet", shading="gouraud", vmin=0, vmax=speed.max())
        ax.streamplot(X, Y, U, V, density=1.5, arrowsize=0.5, color="w", linewidth=0.4)
        ax.add_patch(plt.Circle((0, 0), 0.5 * D, fc="grey"))
        fig.colorbar(im, ax=ax, shrink=0.8, label=r"$|\mathbf{u}|$")
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal", xlim=(x0, x1), ylim=(y0, y1))
        # inset in the lower part of the domain, same color scale
        w = 0.75 * (x1 - x0)
        h = w * (zy[1] - zy[0]) / (zx[1] - zx[0])
        axins = ax.inset_axes([x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0), w, h], transform=ax.transData)
        axins.pcolormesh(Xz, Yz, speed_z, cmap="jet", shading="gouraud", vmin=0, vmax=speed.max())
        axins.streamplot(Xz, Yz, Uz, Vz, density=1.2, arrowsize=0.5, color="w", linewidth=0.4)
        axins.add_patch(plt.Circle((0, 0), 0.5 * D, fc="grey"))
        axins.set(xlim=zx, ylim=zy, aspect="equal", xticks=[], yticks=[])
        ax.indicate_inset_zoom(axins, edgecolor="k")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_pressure(model, cfg, path, n=512):
    """Pressure field (Fig. 8, middle), anchored at p(x_min + D, 0) = 0; white = 0."""
    (x0, y0), (x1, y1) = cfg.domain
    X, Y, _, _, P = predict_grid(model, (x0, x1), (y0, y1), cfg.D, n)
    lo, hi = P.min(), P.max()
    norm = TwoSlopeNorm(0.0, lo, hi) if lo < 0 < hi else None
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 4))
        im = ax.pcolormesh(X, Y, P, cmap=matplotlib.colormaps["RdBu"].reversed(), norm=norm, shading="gouraud")
        ax.add_patch(plt.Circle((0, 0), 0.5 * cfg.D, fc="grey"))
        fig.colorbar(im, ax=ax, shrink=0.8, label="$p$")
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal", xlim=(x0, x1), ylim=(y0, y1))
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def read_log(logs_dir, trial, name):
    """logs/<trial>_<name>.dat -> (epochs (N,), values (N, k))."""
    d = np.loadtxt(Path(logs_dir) / f"{trial}_{name}.dat", ndmin=2)
    return d[:, 0], d[:, 1:]


def plot_history(cfg, logs_dir, trial, path):
    """Objective and constraint losses over the epochs (Fig. 8, right)."""
    epoch, J = read_log(logs_dir, trial, "object")
    _, C = read_log(logs_dir, trial, "constr")
    every = max(1, len(epoch) // 5)                      # markers: about five per curve
    style = dict(lw=1.0, ms=4, markevery=every)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        label, c, ls, m = TERMS["objective"]
        ax.semilogy(epoch, J[:, 0], color=c, ls=ls, marker=m, label=label, **style)
        for k, name in enumerate(cfg.eta):                # constr.dat columns follow cfg.eta
            if name in TERMS:
                label, c, ls, m = TERMS[name]
                ax.semilogy(epoch, C[:, k], color=c, ls=ls, marker=m, label=label, **style)
        ax.set(xlabel="Epochs", ylabel="Losses")
        ax.set_ylim(bottom=1e-12)
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                  columnspacing=1.0, handlelength=2.5)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def draw_all(model, cfg, trial, logs_dir, pic_dir):
    """Every figure of one trial into pic_dir: <trial>_velocity, _pressure, _history.png."""
    pic = Path(pic_dir)
    plot_fields(model, cfg, pic / f"{trial}_velocity.png")
    plot_pressure(model, cfg, pic / f"{trial}_pressure.png")
    plot_history(cfg, logs_dir, trial, pic / f"{trial}_history.png")


class Monitor:
    """FlowSolver hook: every disp2 epochs append the Table 2 quantities to logs/<trial>_forces.dat
    (columns: epoch, C_D, C_L, theta_s [deg], L_w/D); all figures at the last epoch and, with cfg.plot_every,
    every plot_every epochs."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, model, trial, epoch, run_dir):
        run_dir = Path(run_dir)
        cd, cl, ts, lw = table2(model, self.cfg)
        with open(run_dir / "logs" / f"{trial}_forces.dat", "a") as f:
            f.write(f"{epoch:.6e} {cd:.6e} {cl:.6e} {ts:.6e} {lw:.6e}\n")
        print(f"  [epoch {epoch}] C_D {cd:.4f}  C_L {cl:.2e}  theta_s {ts:.2f}  L_w/D {lw:.3f}", flush=True)
        every = self.cfg.plot_every
        if epoch >= self.cfg.epochs or (every and epoch % every == 0):
            draw_all(model, self.cfg, trial, run_dir / "logs", run_dir / "pic")
