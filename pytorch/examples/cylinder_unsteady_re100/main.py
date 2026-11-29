"""March the unsteady flow past a cylinder at Re = 100 (Sec. 3.5).

    python main.py                                       # paper setup, t = 0 -> 90 -> runs/re100_dt0.25_seed0/
    python main.py --t_end 1 --run-name try              # a short march (4 steps)
    python main.py --restart runs/re100_dt0.25_seed0 --t_start 30
                                                         # continue from t = 30 -> runs/re100_dt0.25_seed0_from30/
"""
import argparse
import json
from pathlib import Path

import torch

from nis3d.io_utils import make_run_dir, write_manifest
from nis3d.sampling import as_columns, load_points
from nis3d.solver import FlowSolver
from nis3d.time_marching import History, march, network_at

from config import Config
from diagnostics import StepHook
from problem import UnsteadyCylinderFlow

HERE = Path(__file__).resolve().parent
POINTS = ("interior", "cylinder", "inlet", "outlet", "sides", "anchor")


def load_level(solver, cfg, run, t):
    """Network saved at time level t in run/ckpt; its type is the one scheduled for the step that ended at t."""
    kind, _ = network_at(cfg.network_schedule, t - cfg.dt)
    model = solver.build_model(fourier=(kind == "fourier"))
    model.load_state_dict(torch.load(run / "ckpt" / f"t{t:.2f}.pt", map_location=solver.device, weights_only=True))
    return model


def restart_state(solver, cfg, run, t_start):
    """From a previous run folder: its points, the History (u at t_start - dt and t_start on the interior
    points; the level t = 0 is the fluid at rest) and the network at t_start."""
    saved = json.loads((run / "manifest.json").read_text())["config"]
    if abs(saved["dt"] - cfg.dt) > 1e-12:
        raise ValueError(f"{run} marched with dt = {saved['dt']}, not {cfg.dt}")
    raw = load_points(run / "logs" / "points", POINTS)
    X = as_columns(raw["interior"], solver.device)

    def velocity(t):
        if t < 1e-9:
            return [torch.zeros_like(X[0]), torch.zeros_like(X[0])]
        with torch.no_grad():
            out = load_level(solver, cfg, run, t)(*X)
        return [out[:, 0:1], out[:, 1:2]]

    history = History(cfg.dt)
    history.push(velocity(t_start - cfg.dt))
    history.push(velocity(t_start))
    return raw, history, load_level(solver, cfg, run, t_start)


def copy_forces(run, run_dir, t_start):
    """Start the new logs/forces.dat with the old run's rows up to t_start, so forces.png shows the whole march."""
    old = run / "logs" / "forces.dat"
    if old.exists():
        rows = [r for r in old.read_text().splitlines() if r and float(r.split()[0]) <= t_start + 1e-9]
        (run_dir / "logs" / "forces.dat").write_text("".join(r + "\n" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default=None, help="folder under runs/ (default: built from the settings)")
    parser.add_argument("--overwrite", action="store_true", help="reuse an existing run folder")
    parser.add_argument("--restart", default=None, help="run folder to continue from (its points and checkpoints)")
    parser.add_argument("--t_start", type=float, default=None, help="time level to continue from (with --restart)")
    Config.add_arguments(parser)
    args = parser.parse_args()
    if (args.restart is None) != (args.t_start is None):
        parser.error("--restart and --t_start go together")

    torch.set_default_dtype(torch.float64)
    cfg = Config.from_args(args)
    run_name = args.run_name or cfg.run_name() + (f"_from{args.t_start:g}" if args.restart else "")
    run_dir = make_run_dir(HERE / "runs", run_name, overwrite=args.overwrite)
    write_manifest(run_dir, cfg, run_name=run_name, restart=args.restart, t_start=args.t_start or 0.0)
    print(f"run folder: {run_dir}", flush=True)

    solver = FlowSolver(UnsteadyCylinderFlow(cfg), cfg, run_dir)
    hook = StepHook(cfg)
    if args.restart is None:
        march(solver, cfg, step_hook=hook)
    else:
        old = Path(args.restart)
        points, history, model = restart_state(solver, cfg, old, args.t_start)
        copy_forces(old, run_dir, args.t_start)
        march(solver, cfg, t_start=args.t_start, points=points, history=history, model=model, step_hook=hook)


if __name__ == "__main__":
    main()
