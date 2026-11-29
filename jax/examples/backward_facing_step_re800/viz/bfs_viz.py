"""Figures for the backward-facing step at Re = 800.

Reuses ``viz.viz``'s rcParams / colormap so the constraint-loss plots and
these physics figures share one style. Three figures:

    plot_streamlines            -- streamlines + speed field (Fig. 10)
    plot_keypoints              -- x1, x2, x3 against epochs (Fig. 11b)
    plot_profile_overlay        -- u, v at x = 3, 7, L_out vs Gartling (Fig. 12 layout)
"""

import os

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

# Reuse the rcParams / cmap the constraint-loss plot uses, so this module's
# figures don't drift into a different visual style.
from viz.viz import _cmap  # noqa: F401
from diagnostics import load_reference, REFERENCE_STATIONS


def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def _predict_uvp(predict, XY):
    return np.asarray(predict(jnp.asarray(XY)))


def _grid(cfg, nx=800, ny=80):
    x = np.linspace(0.0, cfg.L_out, nx)
    y = np.linspace(-0.5 * cfg.H, 0.5 * cfg.H, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    XY = np.stack([X.ravel(), Y.ravel()], axis=1)
    return x, y, X, Y, XY


# ------------------------------------------------------- streamlines --------

def plot_streamlines(predict, trial, methodname, pic_dir, cfg,
                     reattach=None, nx=800, ny=80):
    """Speed field + streamlines. If ``reattach`` is passed (the dict
    returned by ``reattachment_points``), the two recirculation extents are
    annotated on the corresponding wall."""
    _ensure_dir(pic_dir)
    x, y, X, Y, XY = _grid(cfg, nx, ny)
    uvp = _predict_uvp(predict, XY)
    U = uvp[:, 0].reshape(X.shape)
    V = uvp[:, 1].reshape(X.shape)
    S = np.hypot(U, V)

    # Long-and-thin: two rows for legibility -- upstream close-up + full.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.6),
                                   gridspec_kw={"height_ratios": [1, 1]})
    for ax, xlim, title in (
        (ax1, (0.0, min(12.0, cfg.L_out)), "near-step (x $\\in$ [0, 12])"),
        (ax2, (0.0, cfg.L_out),            f"full domain (x $\\in$ [0, {cfg.L_out:g}])"),
    ):
        im = ax.pcolormesh(X, Y, S, cmap="viridis", shading="gouraud",
                           vmin=0.0, vmax=max(1.2, float(S.max())))
        ax.streamplot(X, Y, U, V, density=(3.0, 1.0), color="w",
                      linewidth=0.5, arrowsize=0.6)
        # Step corner
        ax.add_patch(plt.Rectangle((-0.02, -0.5), 0.04, 0.5,
                                   facecolor="0.15", edgecolor="none",
                                   zorder=5))
        # Wall lines
        ax.plot([0, cfg.L_out], [ 0.5 * cfg.H,  0.5 * cfg.H], "k-", lw=1)
        ax.plot([0, cfg.L_out], [-0.5 * cfg.H, -0.5 * cfg.H], "k-", lw=1)
        if reattach:
            if reattach.get("x1") is not None and xlim[0] <= reattach["x1"] <= xlim[1]:
                ax.axvline(reattach["x1"], color="tab:red", ls="--", lw=1)
                ax.text(reattach["x1"], -0.48, f" $x_1$ = {reattach['x1']:.2f}",
                        color="tab:red", fontsize=8, va="bottom")
            if reattach.get("x2") is not None and xlim[0] <= reattach["x2"] <= xlim[1]:
                ax.axvline(reattach["x2"], color="tab:orange", ls="--", lw=1)
                ax.text(reattach["x2"], 0.48, f" $x_2$ = {reattach['x2']:.2f}",
                        color="tab:orange", fontsize=8, va="top")
            if reattach.get("x3") is not None and xlim[0] <= reattach["x3"] <= xlim[1]:
                ax.axvline(reattach["x3"], color="tab:green", ls="--", lw=1)
                ax.text(reattach["x3"], 0.48, f" $x_3$ = {reattach['x3']:.2f}",
                        color="tab:green", fontsize=8, va="top")
        ax.set_xlim(*xlim); ax.set_ylim(-0.55, 0.55)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        ax.set_title(f"$|U|$ + streamlines, {title}")
    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.02, pad=0.02, shrink=0.9)
    cbar.set_label("$|U|$")
    path = f"{pic_dir}/{methodname}_{trial}_streamlines.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------- keypoints ----------

GARTLING = {"x1": 6.10, "x2": 4.85, "x3": 10.48}     # Gartling (1990), Table 3


def plot_keypoints(trial, methodname, out_dir, pic_dir):
    """x1, x2, x3 against epochs from logs/<trial>_bfs_scalars.dat (Fig. 11b);
    dashed lines: Gartling's values."""
    _ensure_dir(pic_dir)
    d = np.atleast_2d(np.loadtxt(f"{out_dir}/{trial}_bfs_scalars.dat"))
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for col, (key, color) in enumerate((("x1", "tab:red"), ("x2", "tab:orange"),
                                        ("x3", "tab:green")), start=1):
        ax.plot(d[:, 0], d[:, col], color=color, lw=1.2, label=f"${key[0]}_{key[1]}$")
        ax.axhline(GARTLING[key], color=color, ls="--", lw=0.8)
    ax.set_xlabel("Epochs"); ax.set_ylabel("$x$")
    ax.grid(alpha=.3); ax.legend(frameon=False)
    fig.tight_layout()
    path = f"{pic_dir}/{methodname}_{trial}_keypoints.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------- profiles -----------

# x-axis ranges of the paper's Fig. 12 at each station: (u range, v range); y in [-H/2, H/2]
FIG12_XLIM = {3.0:  ((-0.24, 1.45), (-0.036, 0.0064)),
              7.0:  ((-0.19, 1.21), (-0.04, 0.0)),
              15.0: ((-0.044, 0.90), (-0.006, 0.004))}


def plot_profile_overlay(predict, trial, methodname, pic_dir, cfg, n_y=201):
    """u (top row) and v (bottom row) across the channel at x = 3, 7 and the outlet x = L_out, in the
    layout and axis ranges of Fig. 12; crosses: Gartling (L_out = 30) where tabulated (x = 7, 15)."""
    _ensure_dir(pic_dir)
    stations = [s for s in (3.0, 7.0) if s < cfg.L_out - 1e-9] + [float(cfg.L_out)]
    y = np.linspace(-0.5 * cfg.H, 0.5 * cfg.H, n_y)
    fig, axes = plt.subplots(2, len(stations), figsize=(3.3 * len(stations), 6.4),
                             sharey=True, squeeze=False)
    for j, s in enumerate(stations):
        uvp = _predict_uvp(predict, np.column_stack([np.full_like(y, s), y]))
        ref = load_reference(s) if s in REFERENCE_STATIONS else None
        where = rf"x = L_{{out}} = {s:g}" if s == cfg.L_out else rf"x = {s:g}"
        for i, comp in enumerate(("u", "v")):
            ax = axes[i, j]
            ax.axvline(0.0, color="0.8", lw=0.5, ls=":")
            ax.plot(uvp[:, i], y, color="tab:blue", lw=1.5, label=rf"PECANN: $L_{{out}} = {cfg.L_out:g}$")
            if ref is not None:
                ax.plot(ref[comp], ref["y"], "kx", ms=5, label=r"Gartling: $L_{out} = 30$")
            if s in FIG12_XLIM:
                ax.set_xlim(*FIG12_XLIM[s][i])
            ax.set_ylim(-0.5 * cfg.H, 0.5 * cfg.H)
            ax.set_xlabel(rf"${comp}({where}, y)$")
            if j == 0:
                ax.set_ylabel("$y$")
    axes[1, -1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = f"{pic_dir}/{methodname}_{trial}_profiles.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
