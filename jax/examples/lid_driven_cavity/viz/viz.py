#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from typing import Tuple
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


__all__ = [
    "contour_vel_mag",
    "plot_horiz_vel",
    "plot_vert_vel",
    "plot_update",
    "plot_points",
]


# -----------------------------
# Matplotlib config
# -----------------------------

_params = {
    "image.origin": "lower",
    "image.interpolation": "nearest",
    "image.cmap": "gray",
    "axes.grid": False,
    "savefig.dpi": 150,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "font.size": 14,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "text.usetex": False,
    "figure.figsize": [4, 4],
    "font.family": "serif",
}
plt.rcParams.update(_params)

# Default colormap: reversed RdBu
_cmap = plt.get_cmap("RdBu").reversed()


# -----------------------------
# Small helpers
# -----------------------------

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _colorbar(mappable, min_val, max_val, limit):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    last_axes = plt.gca()
    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    ticks = np.linspace(min_val, max_val, 4, endpoint=True)
    cbar = fig.colorbar(mappable, cax=cax, ticks=ticks)
    cbar.formatter.set_powerlimits((limit, limit))
    plt.sca(last_axes)
    return cbar


def _make_grid(nx: int, ny: int):
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    return np.meshgrid(x, y, indexing="xy")


def _predict_uvp_on_grid(predict, X, Y):
    """`predict` maps (N, 2) -> (N, 3). Returns arrays shaped like X."""
    XY = np.stack([X.reshape(-1), Y.reshape(-1)], axis=1)
    out = np.asarray(predict(XY))
    U, V, P = (out[:, i].reshape(X.shape) for i in range(3))
    return X, Y, U, V, P


# -----------------------------
# Public plotting API
# -----------------------------

def contour_vel_mag(predict, trial, methodname, pic_dir="pic", nx: int = 256, ny: int = 256, stream_density: float = 2.0):
    """
    Saves two figures:
      1) velocity magnitude with streamlines overlay
      2) pressure contour
    Output paths: pic/{methodname}_{trial}_contour_vel_mag.png, pic/{methodname}_{trial}_contour_pres.png
    """
    _ensure_dir(pic_dir)
    # Use provided device if valid, else infer

    # Evaluate once at target resolution
    X, Y = _make_grid(nx, ny)
    Xn, Yn, U, V, P = _predict_uvp_on_grid(predict, X, Y)
    Vmag = np.sqrt(U**2 + V**2)

    # 1) Velocity magnitude + streamlines
    fig = plt.figure(figsize=(4, 4))
    ax = plt.subplot(111)
    # Original code fixed range [0, 1]; keep that for comparability
    pimg = plt.pcolormesh(Xn, Yn, Vmag, cmap=_cmap, shading="gouraud", vmin=0.0, vmax=1.0)
    _colorbar(pimg, min_val=0.0, max_val=1.0, limit=-1)
    ax.axis("scaled")

    # Streamlines
    plt.streamplot(Xn, Yn, U, V, density=stream_density, arrowsize=0.5, arrowstyle='->', color='w', linewidth=0.5)

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xticks(np.linspace(0, 1, 3))
    ax.set_yticks(np.linspace(0, 1, 3))
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_contour_vel_mag.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    # 2) Pressure contour
    fig = plt.figure(figsize=(4, 4))
    ax = plt.subplot(111)
    pmin, pmax = float(np.min(P)), float(np.max(P))
    pimg = plt.pcolormesh(Xn, Yn, P, cmap=_cmap, shading="gouraud")
    _colorbar(pimg, min_val=pmin, max_val=pmax, limit=0)
    ax.axis("scaled")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_xticks(np.linspace(0, 1, 3))
    ax.set_yticks(np.linspace(0, 1, 3))
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_contour_pres.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def plot_horiz_vel(predict, trial, methodname, pic_dir="pic"):
    """Compare u(0.5, y) with Erturk et al. benchmark."""
    _ensure_dir(pic_dir)

    # Load benchmark (y, u)
    data = np.loadtxt("diagnostics/erturku.txt")
    y_b = data[:, 0:1]
    u_b = data[:, 2:3]

    # Predict along x=0.5
    yq = np.linspace(0, 1, 256)[:, None]
    xq = np.full_like(yq, 0.5)
    up = np.asarray(predict(np.concatenate([xq, yq], axis=1)))[:, 0:1]

    fig = plt.figure(figsize=(3, 3))
    ax = plt.subplot(111)
    ax.plot(up, yq, "m", linewidth=1, label="Predicted")
    ax.plot(u_b, y_b, "xk", label="Erturk et al.", markersize=4)
    ax.set_xlabel("$u(0.5, y)$")
    ax.set_ylabel("$y$")
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.legend(frameon=False, fontsize=12)
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_plot_verif_horiz_vel.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def plot_vert_vel(predict, trial, methodname, pic_dir="pic"):
    """Compare v(x, 0.5) with Erturk et al. benchmark."""
    _ensure_dir(pic_dir)

    # Predict along y=0.5
    xq = np.linspace(0, 1, 256)[:, None]
    yq = np.full_like(xq, 0.5)
    vp = np.asarray(predict(np.concatenate([xq, yq], axis=1)))[:, 1:2]

    # Load benchmark (x, v)
    data = np.loadtxt("diagnostics/erturkv.txt")
    x_b = data[:, 0]
    v_b = data[:, 2]

    fig = plt.figure(figsize=(3, 3))
    ax = plt.subplot(111)
    ax.plot(xq, vp, "m", linewidth=1, label="Predicted")
    ax.plot(x_b, v_b, "xk", label="Erturk et al.", markersize=4)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$v(x, 0.5)$")
    ax.set_yticks([-0.3, 0.0, 0.3])
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.legend(frameon=False, fontsize=12)
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_plot_verif_vert_vel.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def plot_update(trial, methodname, out_dir="logs", pic_dir="pic"):
    """Plot loss/objective, lambda, mu, av evolutions from the log directory."""
    _ensure_dir(pic_dir)

    obj_s = np.loadtxt(f"{out_dir}/{trial}_object.dat")
    mu_s = np.loadtxt(f"{out_dir}/{trial}_mu.dat")
    constr_s = np.loadtxt(f"{out_dir}/{trial}_constr.dat")
    lambda_s = np.loadtxt(f"{out_dir}/{trial}_lambda.dat")
    av_s = np.loadtxt(f"{out_dir}/{trial}_av.dat")

    linestyles = ["-", ":", "-.", "--"]
    colors = ["k", "b", "g", "r"]
    markers = ["o", "s", "^", "d"]

    num_all = obj_s.shape[0]

    # Loss terms
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(obj_s[:num_all, 1], label=r"$\mathcal{J}$", linestyle=linestyles[0], color=colors[0],
            linewidth=2, marker=markers[0], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 1], label=r"$\mathcal{C}_{Bu}$", linestyle=linestyles[1], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 2], label=r"$\mathcal{C}_{Bv}$", linestyle=linestyles[2], color=colors[1],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 3], label=r"$\mathcal{C}_{P_{anchor}}$", linestyle=linestyles[3], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 4], label=r"$\mathcal{C}_{Mass}$", linestyle=linestyles[1], color=colors[2],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 5], label=r"$\mathcal{C}_{Momu}$", linestyle=linestyles[1], color=colors[3],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(constr_s[:num_all, 6], label=r"$\mathcal{C}_{Momv}$", linestyle=linestyles[2], color=colors[3],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.set_xlabel("Epochs", fontsize=14)
    ax.set_ylabel("Losses", color="k")
    ax.semilogy()
    ax.set_ylim(1e-8, 1e0)
    ax.legend(prop={"size": 12}, frameon=False)
    plt.tight_layout()
    plt.grid()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_losses.png", dpi=300)
    plt.close(fig)

    # Lambda
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(lambda_s[:num_all, 1], label=r"$\lambda_{Bu}$", linestyle=linestyles[1], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(lambda_s[:num_all, 2], label=r"$\lambda_{Bv}$", linestyle=linestyles[2], color=colors[1],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(lambda_s[:num_all, 3], label=r"$\lambda_{P_{anchor}}$", linestyle=linestyles[3], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(lambda_s[:num_all, 4], label=r"$\lambda_{Mass}$", linestyle=linestyles[1], color=colors[2],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(lambda_s[:num_all, 5], label=r"$\lambda_{Momu}$", linestyle=linestyles[1], color=colors[3],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(lambda_s[:num_all, 6], label=r"$\lambda_{Momv}$", linestyle=linestyles[2], color=colors[3],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.set_xlabel("Epochs", fontsize=14)
    ax.set_ylabel("Lagrange Mult.", color="k")
    ax.semilogy()
    ax.legend(prop={"size": 12}, frameon=False)
    plt.tight_layout()
    plt.grid()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_lambda.png", dpi=300)
    plt.close(fig)

    # Mu
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(mu_s[:num_all, 1], label=r"$\mu_{Bu}$", linestyle=linestyles[1], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(mu_s[:num_all, 2], label=r"$\mu_{Bv}$", linestyle=linestyles[2], color=colors[1],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(mu_s[:num_all, 3], label=r"$\mu_{P_{anchor}}$", linestyle=linestyles[3], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(mu_s[:num_all, 4], label=r"$\mu_{Mass}$", linestyle=linestyles[1], color=colors[2],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(mu_s[:num_all, 5], label=r"$\mu_{Momu}$", linestyle=linestyles[1], color=colors[3],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.plot(mu_s[:num_all, 6], label=r"$\mu_{Momv}$", linestyle=linestyles[2], color=colors[3],
            linewidth=2, marker=markers[2], markersize=5, markevery=max(1, num_all // 10))
    ax.set_xlabel("Epochs", fontsize=14)
    ax.set_ylabel("Penalty Para.", color="k")
    ax.semilogy()
    ax.legend(prop={"size": 12}, frameon=False)
    plt.tight_layout()
    plt.grid()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_mu.png", dpi=300)
    plt.close(fig)

    # Av
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(av_s[:num_all, 1], label=r"$\nu_{entr}$", linestyle=linestyles[1], color=colors[1],
            linewidth=2, marker=markers[1], markersize=5, markevery=max(1, num_all // 10))
    ax.set_xlabel("Epochs", fontsize=14)
    ax.set_ylabel("Artificial Viscosity", color="k")
    ax.semilogy()
    ax.legend(prop={"size": 12}, frameon=False)
    plt.tight_layout()
    plt.grid()
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_av.png", dpi=300)
    plt.close(fig)



def plot_points(trial, methodname, out_dir="logs", pic_dir="pic"):
    """Collocation points of a run, read back from logs/: interior (grey) and boundary (black)."""
    _ensure_dir(pic_dir)
    dom = np.loadtxt(f"{out_dir}/{trial}_dom.dat", ndmin=2)
    bc = np.loadtxt(f"{out_dir}/{trial}_bc.dat", ndmin=2)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(dom[:, 0], dom[:, 1], s=0.3, c="0.55", linewidths=0, label=f"interior ({len(dom)})")
    ax.scatter(bc[:, 0], bc[:, 1], s=2.0, c="k", linewidths=0, label=f"boundary ({len(bc)})")
    ax.set_aspect("equal")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=10,
              frameon=False, markerscale=6, handletextpad=0.2)
    plt.savefig(f"{pic_dir}/{methodname}_{trial}_points.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
