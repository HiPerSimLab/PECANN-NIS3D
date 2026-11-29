"""Training loop for the backward-facing step (JAX/Flax, CAPU + L-BFGS).

The epochs run in chunks of cfg.chunk_size inside one compiled lax.scan, as in the cavity case. Between
chunks Python writes the per-epoch PECANN logs (logs/<trial>_*.dat) and prints one progress line; every
cfg.eval_every epochs it appends the step's keypoints to logs/<trial>_bfs_scalars.dat:

    epoch  x1  x2  x3  u_rel_l2(x=7)  v_rel_l2(x=7)  u_rel_l2(x=15)  v_rel_l2(x=15)  Q_out  Q_out_err

x1 is the reattachment point of the lower-wall eddy, x2 and x3 the separation and reattachment points of the
upper-wall eddy (NaN when not found). The profile errors are against Gartling (NaN for a station beyond the
outlet); Q_out is the outlet flux and Q_out_err its error. At the end the final checkpoint is saved; the
figures are drawn by post.py.
"""
import os

import numpy as np
import jax
import jax.numpy as jnp

from config import Config
from data import sampling_spatio
from diagnostics import reattachment_points, profile_error, flux_balance
from nis3d_jax.io_utils import ensure_dirs, MetricWriter, save_checkpoint, default_device
from nis3d_jax.networks import NavierStokesNet, stats
from nis3d_jax.pecann_capu import init_pecann_state, make_optimizer, make_epoch_step
from physics import PDE_opt, boundary_opt

# Outlet constraints by name (config.OUTLET_NAMES); r is the dict returned by physics.boundary_opt.
OUTLET_TERMS = {
    "C_Q":    lambda r: r["flux_res"] ** 2,             # global mass flow rate
    "C_Bp_x": lambda r: (r["p_x_out"] ** 2).mean(),     # dp/dx = 0
    "C_Bu_x": lambda r: (r["u_x_out"] ** 2).mean(),     # du/dx = 0
    "C_Bv_x": lambda r: (r["v_x_out"] ** 2).mean(),     # dv/dx = 0
}


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = default_device()
        self.nu = jnp.asarray(cfg.nu, dtype=cfg.dtype)
        self.eta = jnp.asarray(cfg.eta_vec, dtype=cfg.dtype).reshape(-1, 1)
        ensure_dirs(cfg)

    def build_model(self):
        cs = stats(self.cfg.domain_spatio)
        return NavierStokesNet(
            layers=self.cfg.net_layers(),
            fourier_features=self.cfg.fourier_features,
            sigma=self.cfg.sigma,
            mean=tuple(cs[0, :].tolist()),
            stdev=tuple(cs[1, :].tolist()),
        )

    def init_variables(self, model, key):
        k_p, k_c = jax.random.split(key)
        dummy = jnp.zeros((1, self.cfg.in_dim), dtype=self.cfg.dtype)
        return model.init({"params": k_p, "constants": k_c}, dummy)

    # -------------------------------------------------------- eval / loss --
    def make_eval_fn(self, model, constants, XY_dm, XY_stp, XY_inl, XY_side, XY_out, XY_p):
        """eval_fn(params, av) -> (objective, constr (K, 1), entropy_linf), in the order of
        cfg.constraint_names: C_Fu, C_Fv, C_M, C_Bu, C_Bv, C_p_an, then the outlet terms."""
        cfg, nu, apply_fn = self.cfg, self.nu, model.apply
        outlet_terms = [OUTLET_TERMS[name] for name in cfg.constraint_names[6:]]

        def eval_fn(params, av):
            variables = {"params": params, "constants": constants}
            mom_u, mom_v, div, ppsn, ent = PDE_opt(apply_fn, variables, XY_dm, nu, av)
            r = boundary_opt(apply_fn, variables, XY_stp, XY_inl, XY_side, XY_out, XY_p,
                             height_in=cfg.h_inlet, height_out=cfg.H, y_top_inlet=0.5 * cfg.H)
            objective = (ppsn ** 2).mean()                  # pressure Poisson
            base = [
                (mom_u ** 2).mean(),         # C_Fu
                (mom_v ** 2).mean(),         # C_Fv
                (div ** 2).mean(),           # C_M
                (r["res_u_bc"] ** 2).mean(), # C_Bu  (inlet, step face, walls)
                (r["res_v_bc"] ** 2).mean(), # C_Bv
                (r["p_anchor"] ** 2).mean(), # C_p_an
            ]
            constr = jnp.stack(base + [term(r) for term in outlet_terms]).reshape(-1, 1)
            return objective, constr, ent

        return eval_fn

    # ------------------------------------------------------------ logging --
    def _log_case_scalars(self, model, variables, trial, epoch):
        """Append one row to logs/<trial>_bfs_scalars.dat (columns: see the module docstring)."""
        cfg = self.cfg
        r = reattachment_points(model, variables, cfg)
        in_domain = lambda s: s <= cfg.L_out + 1e-9
        p7 = profile_error(model, variables, 7.0) if in_domain(7.0) else None
        p15 = profile_error(model, variables, 15.0) if in_domain(15.0) else None
        fb = flux_balance(model, variables, cfg, stations=(None,))
        Q_out = fb["rows"][-1]["Q"]
        Q_err = fb["rows"][-1]["err_abs"]

        nan = float("nan")
        def _f(v): return nan if v is None else float(v)
        def _e(p, k): return nan if p is None else float(p[k])
        row = np.array([[float(epoch),
                         _f(r["x1"]), _f(r["x2"]), _f(r["x3"]),
                         _e(p7, "u_rel_l2"), _e(p7, "v_rel_l2"),
                         _e(p15, "u_rel_l2"), _e(p15, "v_rel_l2"),
                         Q_out, Q_err]])
        path = os.path.join(cfg.out_dir, f"{trial}_bfs_scalars.dat")
        with open(path, "ab" if os.path.exists(path) else "wb") as fh:
            np.savetxt(fh, row, fmt="%.6e", delimiter=" ")
        u7 = "n/a" if p7 is None else f"{p7['u_rel_l2']:.3e}"
        u15 = "n/a" if p15 is None else f"{p15['u_rel_l2']:.3e}"
        print(f"  [epoch {int(epoch)}] x1 = {r['x1']}  x2 = {r['x2']}  x3 = {r['x3']}  |  "
              f"u@7 = {u7}  u@15 = {u15}  |  Q_out = {Q_out:.4f} (err {Q_err:+.3e})", flush=True)

    # ---------------------------------------------------------------- run --
    def run_trial(self, trial: int):
        cfg = self.cfg
        key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), trial)
        init_key, data_key = jax.random.split(key)

        model = self.build_model()
        variables = self.init_variables(model, init_key)
        params, constants = variables["params"], variables["constants"]
        print(f"Re = {cfg.Re}  ->  nu = 1/Re = {cfg.nu:.6e}   (u_mean = 1, H = 1)")
        print(f"domain: x in [0, {cfg.L_out:g}], y in [-{0.5 * cfg.H:g}, {0.5 * cfg.H:g}]   "
              f"h_step = {cfg.h:g}   h_inlet = {cfg.h_inlet:g}   anchor p{tuple(cfg.p_anchor_xy)} = 0")
        print(f"layers: {cfg.net_layers()}  fourier={cfg.fourier_features}  "
              f"trainable params {sum(x.size for x in jax.tree.leaves(params))}  device {self.device}")

        seed = int(jax.random.randint(data_key, (), 0, 2 ** 31 - 1))
        XY_dm, XY_stp, XY_inl, XY_side, XY_out = sampling_spatio(cfg, seed=seed)
        XY_p = jnp.asarray([list(cfg.p_anchor_xy)], dtype=cfg.dtype)
        print(f"points: interior {XY_dm.shape[0]}, step {XY_stp.shape[0]}, inlet {XY_inl.shape[0]}, "
              f"walls {XY_side.shape[0]}, outlet {XY_out.shape[0]}")
        print(f"outlet_mode: {cfg.outlet_mode}  |  constraints ({cfg.num_lambda}): "
              f"{list(cfg.constraint_names)}", flush=True)
        for nm, arr in (("dom", XY_dm), ("stp", XY_stp), ("inl", XY_inl), ("side", XY_side),
                        ("out", XY_out), ("p_anchor", XY_p)):
            np.savetxt(os.path.join(cfg.out_dir, f"{trial}_{nm}.dat"), np.asarray(arr),
                       fmt="%.6e", delimiter=" ")
        with open(os.path.join(cfg.out_dir, f"{trial}_constraint_names.txt"), "w") as fh:
            fh.write("\n".join(cfg.constraint_names) + "\n")

        eval_fn = self.make_eval_fn(model, constants, XY_dm, XY_stp, XY_inl, XY_side, XY_out, XY_p)
        opt = make_optimizer(cfg)
        epoch_body = make_epoch_step(eval_fn, opt, self.eta, cfg, self.nu)
        run_chunk = jax.jit(lambda c, e: jax.lax.scan(epoch_body, c, e))

        av0 = jnp.asarray(5e-3 * (1.0 if cfg.artif_visc else 0.0), dtype=cfg.dtype)
        carry = (params, opt.init(params), init_pecann_state(cfg.num_lambda, cfg.dtype),
                 av0, jnp.asarray(0.0, dtype=cfg.dtype))
        writer = MetricWriter(trial, cfg.out_dir)

        done = 0
        while done < cfg.epochs:
            n = min(cfg.chunk_size, cfg.epochs - done)
            epochs = jnp.arange(done + 1, done + n + 1, dtype=cfg.dtype)
            carry, logs = run_chunk(carry, epochs)
            h = jax.tree.map(lambda a: np.asarray(jax.device_get(a)), logs)
            writer.extend(h["epoch"], h["Mu"], h["Lambda"], h["constr"],
                          h["objective"], h["Bar_v"], h["av"])
            done += n
            constr = " ".join(f"{nm}={v:.2e}" for nm, v in zip(cfg.constraint_names, h["constr"][-1].ravel()))
            print(f"epoch {done} | loss {float(h['loss'][-1]):.3e} | obj {float(h['objective'][-1]):.3e} | "
                  f"{constr}", flush=True)
            if done % cfg.eval_every == 0 or done >= cfg.epochs:
                self._log_case_scalars(model, {"params": carry[0], "constants": constants}, trial, done)

        variables = {"params": carry[0], "constants": constants}
        print(f"final checkpoint: {save_checkpoint(variables, trial, cfg)}", flush=True)
        return variables

    def run(self):
        for trial in range(1, self.cfg.trials + 1):
            self.run_trial(trial)
