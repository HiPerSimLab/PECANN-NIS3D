"""Table 3 over several trials: final x1, x2, x3 as mean +- std (ddof = 1) against Gartling, and the
keypoints against epochs with a mean +- std band.

    python aggregate.py                          # runs/L15_mdot_pgrad_t*  -> runs/aggregate.png
    python aggregate.py runs/L15_full_t* --out runs/aggregate_full.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GARTLING = {"x1": 6.100, "x2": 4.850, "x3": 10.480}      # Gartling (1990), Table 3
KEYS = ("x1", "x2", "x3")                                # columns 1-3 of logs/1_bfs_scalars.dat


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="*", help="run folders (default: runs/L15_mdot_pgrad_t*)")
    p.add_argument("--out", default=os.path.join(HERE, "runs", "aggregate.png"))
    args = p.parse_args()

    runs = sorted(args.run_dirs or glob.glob(os.path.join(HERE, "runs", "L15_mdot_pgrad_t*")))
    if not runs:
        raise SystemExit("no run folders found")
    data = [np.atleast_2d(np.loadtxt(os.path.join(r, "logs", "1_bfs_scalars.dat"))) for r in runs]

    final = np.array([d[-1, 1:4] for d in data])          # (trials, 3)
    print(f"{'run':<28}{'epoch':>8}" + "".join(f"{k:>10}" for k in KEYS))
    for r, d in zip(runs, data):
        print(f"{os.path.basename(os.path.normpath(r)):<28}{int(d[-1, 0]):>8}"
              + "".join(f"{v:>10.4f}" for v in d[-1, 1:4]))
    mean = np.nanmean(final, axis=0)
    std = np.nanstd(final, axis=0, ddof=1) if len(runs) > 1 else np.zeros(3)
    print(f"mean +- std over {len(runs)} trials:   "
          + "   ".join(f"{k} {m:.3f} +- {s:.3f} ({100 * (m / GARTLING[k] - 1):+.2f} % vs Gartling)"
                       for k, m, s in zip(KEYS, mean, std)))

    n = min(len(d) for d in data)                          # common epochs
    epochs = data[0][:n, 0]
    X = np.stack([d[:n, 1:4] for d in data])               # (trials, n, 3)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for j, (ax, k) in enumerate(zip(axes, KEYS)):
        for i in range(len(runs)):
            ax.plot(epochs, X[i, :, j], color="0.75", lw=0.6)
        m = np.nanmean(X[:, :, j], axis=0)
        s = np.nanstd(X[:, :, j], axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(m)
        ax.plot(epochs, m, "b-", lw=1.4, label=f"mean of {len(runs)} trials")
        ax.fill_between(epochs, m - s, m + s, color="b", alpha=0.2, lw=0)
        ax.axhline(GARTLING[k], color="k", ls="--", lw=0.8, label="Gartling")
        ax.set(xlabel="Epochs", ylabel=f"${k[0]}_{k[1]}$")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
