"""Redraw the figures of a march from its checkpoints and logs, without training (finished or still running),
and print the Sec. 3.5 numbers: peak lift, shedding period, Strouhal number and mean drag.

    python postprocess.py runs/re100_dt0.25_seed0                    # into the run's pic/
    python postprocess.py runs/re100_dt0.25_seed0 --out tmp/         # somewhere else
    python postprocess.py runs/re100_dt0.25_seed0 --times 60 90      # vorticity at these times only
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from config import Config
from diagnostics import plot_forces, plot_steps, plot_vorticity, read_forces, shedding, step_summary
from nis3d.networks import FCNet
from nis3d.time_marching import network_at


def load_config(run):
    saved = json.loads((run / "manifest.json").read_text())["config"]      # the run's own settings
    return Config(**{f.name: saved[f.name] for f in fields(Config) if f.init and f.name in saved})


def load_level(cfg, run, t):
    """Network saved at time level t (on the CPU); its type is the one scheduled for the step that ended at t."""
    kind, _ = network_at(cfg.network_schedule, t - cfg.dt)
    model = FCNet(2, 3, cfg.n_hidden, cfg.width, fourier=(kind == "fourier"), sigma=cfg.sigma, domain=cfg.domain)
    model.load_state_dict(torch.load(run / "ckpt" / f"t{t:.2f}.pt", map_location="cpu", weights_only=True))
    return model


def snapshot_times(cfg, run):
    """Saved levels that are multiples of snapshot_every, plus the last saved level."""
    saved = sorted(float(p.stem[1:]) for p in (run / "ckpt").glob("t*.pt") if not p.stem.endswith("_optim"))
    every = cfg.snapshot_every
    times = [t for t in saved if every and abs(t / every - round(t / every)) < 1e-9]
    if saved and (not times or times[-1] != saved[-1]):
        times.append(saved[-1])
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="run folder, e.g. runs/re100_dt0.25_seed0")
    parser.add_argument("--out", default=None, help="output folder (default: the run's pic/)")
    parser.add_argument("--times", type=float, nargs="+", default=None,
                        help="vorticity snapshot times (default: every snapshot_every, and the last level)")
    parser.add_argument("--n_periods", type=int, default=5, help="shedding periods to average over")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    run = Path(args.run_dir)
    cfg = load_config(run)
    out = Path(args.out) if args.out else run / "pic"
    out.mkdir(parents=True, exist_ok=True)

    for t in args.times or snapshot_times(cfg, run):
        if not (run / "ckpt" / f"t{t:.2f}.pt").exists():
            print(f"  no checkpoint at t = {t:.2f}, skipped")
            continue
        plot_vorticity(load_level(cfg, run, t), cfg, t, out / f"vorticity_t{t:.2f}.png")

    tt, cd, cl = read_forces(run / "logs")
    plot_forces(cfg, tt, cd, cl, out / "forces.png")
    plot_steps(cfg, run / "logs", out / "steps.png")

    peak, peak_std, T, St = shedding(tt, cl, args.n_periods)
    cd_mean = cd[tt >= tt[-1] - args.n_periods * T].mean() if np.isfinite(T) else float("nan")
    steps = step_summary(run / "logs")
    print(f"{run.name}: t = {tt[-1]:.2f}, {len(steps)} steps, {steps[:, 1].sum():.0f} epochs   figures in {out}/")
    print(f"  last {args.n_periods} periods: peak C_L {peak:.4f} +- {peak_std:.4f}   T {T:.2f}   St {St:.4f}"
          f"   mean C_D {cd_mean:.4f}")


if __name__ == "__main__":
    main()
