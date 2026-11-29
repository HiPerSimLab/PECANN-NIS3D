import time
from datetime import datetime
from pathlib import Path

import torch
from pecann_capu import PECANNState, PECANNTrainer

from .entropy_viscosity import make_viscosity
from .io_utils import MetricLog, update_manifest
from .networks import FCNet, xavier_init
from .sampling import as_columns, save_points


class FlowSolver:
    """PECANN-CAPU training of one Problem, one trial per call (the loop of every old trainer).

    cfg fields used here: Re, seed, device, n_hidden, width, fourier, sigma, domain,
    adam_lr, lbfgs_start_epoch, lbfgs_line_search, 
    epochs, disp, disp2, early_stop, viscosity, viscosity_params (+ what Problem uses).
    monitor(model, trial, epoch, run_dir) is an optional per-example hook (plots, accuracy),
    called every disp2 epochs and at the end.
    """

    def __init__(self, problem, cfg, run_dir, monitor=None):
        self.problem, self.cfg, self.run_dir, self.monitor = problem, cfg, Path(run_dir), monitor
        self.device = torch.device(cfg.device if cfg.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.nu = 1.0 / cfg.Re

    def build_model(self, fourier=None):
        """FCNet for this problem; fourier overrides cfg.fourier (time marching switches networks)."""
        p, c = self.problem, self.cfg
        fourier = c.fourier if fourier is None else fourier
        in_dim = p.dim + (1 if p.time == "spacetime" else 0)
        model = FCNet(in_dim, p.dim + 1, c.n_hidden, c.width, fourier=fourier, sigma=c.sigma,
                      domain=c.domain).to(self.device)
        model.apply(xavier_init)            # after .to(device), as in the paper code
        return model

    def run_trial(self, trial, points=None):
        """Train one trial. points: optional {name: (N,k) tensor} to reuse instead of sampling."""
        c, p, dev = self.cfg, self.problem, self.device
        torch.manual_seed(c.seed + trial)
        model = self.build_model()
        raw = p.sample() if points is None else points
        save_points(raw, self.run_dir / "logs" / f"points_{trial}")
        pts = {k: as_columns(v, dev) for k, v in raw.items()}
        model, epoch = self.train(model, pts, tag=trial, epochs=c.epochs)
        update_manifest(self.run_dir, end_time=datetime.now().isoformat(timespec="seconds"),
                        status="completed", last_epoch=epoch)
        return model

    def train(self, model, pts, tag, epochs, hist=None):
        """One PECANN-CAPU optimization of model on pts: fresh ALM state and viscosity, Adam -> L-BFGS,
        optional early stop. tag names the files: logs/<tag>_*.dat, ckpt/<tag>.pt (a trial number, or
        "t30.25" for a time step). hist: BDF history for time marching. Returns (model, last epoch)."""
        c, p, dev = self.cfg, self.problem, self.device
        logs, ckpt = self.run_dir / "logs", self.run_dir / "ckpt"

        optim = torch.optim.Adam(model.parameters(), lr=c.adam_lr)
        using_lbfgs = False

        ones = torch.ones(len(c.eta), 1, dtype=torch.get_default_dtype(), device=dev)
        state = PECANNState(Lambda=ones.clone(), Mu=ones.clone(), Bar_v=torch.zeros_like(ones),
                            previous_loss=torch.tensor(float("inf"), dtype=ones.dtype, device=dev))
        visc = make_viscosity(c.viscosity, self.nu, device=dev, **c.viscosity_params)

        last = {}

        def eval_fn(mdl, training=True):
            objective, constr, r_inf = p.evaluate(mdl, pts, self.nu, visc.value, hist=hist)
            last["r_inf"] = r_inf           # the final call of engine.step is the accepted state
            return objective, constr

        engine = PECANNTrainer(eval_fn, p.eta(dev))       # CA-ALM omega, zeta, eps: pecann_capu defaults
        log = MetricLog(logs, tag)

        for epoch in range(1, epochs + 1):
            if not using_lbfgs and c.lbfgs_start_epoch is not None and epoch > c.lbfgs_start_epoch:
                optim = torch.optim.LBFGS(model.parameters(), line_search_fn=c.lbfgs_line_search)
                using_lbfgs = True

            tic = time.perf_counter()
            objective, constr, loss = engine.step(model, optim, state, using_lbfgs)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - tic

            # state BEFORE this epoch's dual / viscosity update, as in the paper logs
            log.append(epoch, object=objective, constr=constr, loss=loss, mu=state.Mu,
                       **{"lambda": state.Lambda}, bar_v=state.Bar_v, av=visc.value,
                       ent=last["r_inf"], time=seconds)

            engine.update_alm(state, constr, loss)
            visc.update(last["r_inf"], epoch)

            if epoch % c.disp2 == 0:
                log.flush()
                torch.save(model.state_dict(), ckpt / f"{tag}.pt")
                torch.save(optim.state_dict(), ckpt / f"{tag}_optim.pt")
                print(f"{tag} epoch {epoch} | loss {loss.item():.3e} | obj {objective.item():.3e} | "
                      f"constr max {constr.max().item():.3e} | nu_a {visc.value.item():.3e} | "
                      f"{seconds:.3f} s/epoch", flush=True)
                if self.monitor is not None:
                    self.monitor(model, tag, epoch, self.run_dir)

            if c.early_stop and epoch % c.disp == 0 and constr.max().item() < c.early_stop:
                print(f"{tag}: early stop at epoch {epoch} (max constraint < {c.early_stop:g})", flush=True)
                break

        log.flush()
        torch.save(model.state_dict(), ckpt / f"{tag}.pt")
        torch.save(optim.state_dict(), ckpt / f"{tag}_optim.pt")
        if self.monitor is not None and epoch % c.disp2 != 0:      # not already called this epoch
            self.monitor(model, tag, epoch, self.run_dir)
        return model, epoch
