"""Draw every figure of a trial from its checkpoint and logs, without training (finished or still running),
and print the Table 4 errors. With several run folders: also their mean +- std and the 5-trial Fig. 13.

    python postprocess.py runs/beltrami_re1_mlp_t1                  # into the run's pic/
    python postprocess.py runs/beltrami_re1_mlp_t1 --out tmp/       # somewhere else
    python postprocess.py runs/beltrami_re1_mlp_t* --out tmp/       # each trial + errors_trials.png in tmp/
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from config import Config
from diagnostics import COMPONENTS, draw_all, plot_errors
from nis3d.networks import FCNet


def load(run):
    manifest = json.loads((run / "manifest.json").read_text())
    saved = manifest["config"]                                         # the run's own settings
    cfg = Config(**{f.name: saved[f.name] for f in fields(Config) if f.init and f.name in saved})
    trial = manifest["trial"]
    model = FCNet(4, 4, cfg.n_hidden, cfg.width, fourier=cfg.fourier, sigma=cfg.sigma, domain=cfg.domain)
    model.load_state_dict(torch.load(run / "ckpt" / f"{trial}.pt", map_location="cpu", weights_only=True))
    return cfg, trial, model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", help="one or more run folders, e.g. runs/beltrami_re1_mlp_t1")
    parser.add_argument("--out", default=None, help="output folder (default: each run's pic/)")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    all_E = []
    for name in args.run_dirs:
        run = Path(name)
        cfg, trial, model = load(run)
        out = Path(args.out) / run.name if args.out and len(args.run_dirs) > 1 else \
            Path(args.out) if args.out else run / "pic"
        out.mkdir(parents=True, exist_ok=True)
        times, E = draw_all(model, cfg, trial, run / "logs", out)
        all_E.append(E)
        print(f"{run.name}: rel L2 (temporal mean)  " +
              "  ".join(f"{c} {v:.3e}" for c, v in zip(COMPONENTS, E.mean(axis=0))) + f"   figures in {out}/")
    if len(all_E) > 1:
        m = np.array([E.mean(axis=0) for E in all_E])                 # (n_trials, 4): Table 4 per trial
        print(f"mean +- std over {len(m)} trials:  " +
              "  ".join(f"{c} {a:.3e} +- {s:.2e}" for c, a, s in zip(COMPONENTS, m.mean(0), m.std(0))))
        dest = Path(args.out) if args.out else Path(args.run_dirs[0]).parent
        plot_errors(times, np.array(all_E), dest / "errors_trials.png")
        print(f"5-trial Fig. 13: {dest / 'errors_trials.png'}")


if __name__ == "__main__":
    main()
