"""Objective, constraint, lambda and mu histories read back from logs/ (Fig. 11a)."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_cmap = plt.get_cmap("RdBu").reversed()
plt.rcParams.update({"font.size": 11, "savefig.dpi": 150})


def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)


# LaTeX rendering per short-name; anything unknown falls back to a raw
# ``$C_{name}$`` string, so a mode we add later gets a sensible legend
# without touching this file.
_LBL_MAP = {
    "C_Fu":   r"$\mathcal{C}_{F_u}$",
    "C_Fv":   r"$\mathcal{C}_{F_v}$",
    "C_M":    r"$\mathcal{C}_{M}$",
    "C_Bu":   r"$\mathcal{C}_{B_u}$",
    "C_Bv":   r"$\mathcal{C}_{B_v}$",
    "C_p_an": r"$\mathcal{C}_{p,\mathrm{an}}$",
    "C_Q":    r"$\mathcal{C}_{Q}$",
    "C_Bp_x": r"$\mathcal{C}_{\partial p/\partial x}$",
    "C_Bu_x": r"$\mathcal{C}_{\partial u/\partial x}$",
    "C_Bv_x": r"$\mathcal{C}_{\partial v/\partial x}$",
}


def _labels_from(names):
    return [_LBL_MAP.get(n, fr"$\mathcal{{C}}_{{\mathrm{{{n}}}}}$") for n in names]


def _fallback_labels(trial, out_dir, ncols):
    """Recover constraint names from the sidecar file the trainer writes;
    if it's missing (older run), fall back to ``C1..Cn``."""
    path = f"{out_dir}/{trial}_constraint_names.txt"
    try:
        with open(path) as fh:
            names = [ln.strip() for ln in fh if ln.strip()]
    except OSError:
        names = [f"C{i+1}" for i in range(ncols)]
    return names


def plot_update(trial, methodname, out_dir="logs", pic_dir="pic",
                labels=None):
    """Objective + K constraints, and the Lambda / Mu evolutions.

    K = active constraint-vector length (cfg.num_lambda). Legend labels
    come from ``labels`` (a tuple of short names like ``cfg.constraint_names``);
    if omitted, they are read from ``{trial}_constraint_names.txt``.
    """
    _ensure_dir(pic_dir)
    try:
        obj = np.loadtxt(f"{out_dir}/{trial}_object.dat")
        con = np.loadtxt(f"{out_dir}/{trial}_constr.dat")
        lam = np.loadtxt(f"{out_dir}/{trial}_lambda.dat")
        mu = np.loadtxt(f"{out_dir}/{trial}_mu.dat")
    except OSError:
        return
    obj, con, lam, mu = (np.atleast_2d(a) for a in (obj, con, lam, mu))

    ncols = con.shape[1] - 1
    names = list(labels) if labels is not None else _fallback_labels(trial, out_dir, ncols)
    latex = _labels_from(names)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.semilogy(obj[:, 0], np.abs(obj[:, 1]), "k-", lw=2, label=r"$\mathcal{J}$")
    for j in range(1, con.shape[1]):
        ax.semilogy(con[:, 0], np.abs(con[:, j]), lw=1,
                    label=latex[j - 1] if j - 1 < len(latex) else None)
    ax.set_xlabel("Epochs"); ax.set_ylabel("Losses")
    ax.legend(fontsize=7, frameon=False, ncol=2); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{pic_dir}/{methodname}_{trial}_losses.png", dpi=300)
    plt.close(fig)

    for arr, nm in ((lam, "lambda"), (mu, "mu")):
        fig, ax = plt.subplots(figsize=(5, 4))
        for j in range(1, arr.shape[1]):
            ax.semilogy(arr[:, 0], np.abs(arr[:, j]), lw=1,
                        label=latex[j - 1] if j - 1 < len(latex) else None)
        ax.set_xlabel("Epochs"); ax.set_ylabel(nm)
        ax.legend(fontsize=7, frameon=False, ncol=2); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{pic_dir}/{methodname}_{trial}_{nm}.png", dpi=300)
        plt.close(fig)
