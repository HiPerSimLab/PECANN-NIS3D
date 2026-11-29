from datetime import datetime

import torch

from .io_utils import update_manifest
from .navier_stokes import BDF
from .sampling import as_columns, save_points


class History:
    """Velocity on the interior points at the last two time levels (kept in memory).
    One level stored -> BDF1 (backward Euler, the first step of a march or of a new network type);
    two -> BDF2, Eq. (24)."""

    def __init__(self, dt):
        self.dt = dt
        self.levels = []                     # [u^{n-1}, u^n], each a list of d (N,1) tensors

    def push(self, U):
        self.levels = (self.levels + [[u.detach() for u in U]])[-2:]

    def keep_latest(self):
        """Keep u^n only, so that the next step is BDF1."""
        self.levels = self.levels[-1:]

    def bdf(self):
        if len(self.levels) == 1:
            (un,) = self.levels
            return BDF(1.0, self.dt, [-u for u in un])
        unm1, un = self.levels
        return BDF(1.5, self.dt, [-2 * a + 0.5 * b for a, b in zip(un, unm1)])


def network_at(schedule, t):
    """schedule: [(t_from, "mlp" | "fourier", max_epochs), ...] sorted by t_from -> entry in force at t."""
    current = None
    for t_from, kind, epochs in schedule:
        if t >= t_from - 1e-9:
            current = (kind, epochs)
    if current is None:
        raise ValueError(f"no network scheduled at t = {t}")
    return current


def march(solver, cfg, t_start=0.0, points=None, history=None, model=None, step_hook=None):
    """Discrete-time marching (Sec. 3.5): one network per time step, trained with PECANN-CAPU.

    cfg: dt, t_end, seed, network_schedule, early_stop (+ everything FlowSolver uses).
    Fresh start (default): sample points, u(t_start) = 0, first step BDF1, then BDF2.
    Restart: pass the saved points, a History holding u at t_start - dt and t_start, and the model
    trained at t_start. Within a network type the previous step's weights are the starting point
    (transfer learning); when the schedule switches type, a newly initialized network starts from
    the latest velocity alone (BDF1, then BDF2).
    step_hook(model, t, run_dir) runs after every step (e.g. forces).
    """
    p, dev, run_dir = solver.problem, solver.device, solver.run_dir
    torch.manual_seed(cfg.seed)
    raw = p.sample() if points is None else points
    save_points(raw, run_dir / "logs" / "points")
    pts = {k: as_columns(v, dev) for k, v in raw.items()}
    X = pts["interior"]

    if history is None:
        history = History(cfg.dt)
        history.push([torch.zeros_like(X[0]) for _ in range(p.dim)])      # zero initial velocity

    n_steps = round((cfg.t_end - t_start) / cfg.dt)
    for n in range(n_steps):
        t0 = t_start + n * cfg.dt
        t1 = t0 + cfg.dt
        kind, epochs = network_at(cfg.network_schedule, t0)
        fourier = kind == "fourier"
        if model is None or model.fourier != fourier:
            model = solver.build_model(fourier=fourier)                    # new network type: fresh init
            history.keep_latest()                                          # from u(t0) alone: BDF1, then BDF2
        model, _ = solver.train(model, pts, tag=f"t{t1:.2f}", epochs=epochs, hist=history.bdf())
        with torch.no_grad():
            out = model(*X)
        history.push([out[:, i:i + 1] for i in range(p.dim)])
        if step_hook is not None:
            step_hook(model, t1, run_dir)

    update_manifest(run_dir, end_time=datetime.now().isoformat(timespec="seconds"),
                    status="completed", last_time=round(t_start + n_steps * cfg.dt, 10))
    return model, history
