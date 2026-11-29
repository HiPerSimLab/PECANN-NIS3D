"""Training loop with timing and accuracy logs (JAX, App. C).

The epochs run in chunks of RECORD_EVERY inside one compiled lax.scan; between
chunks Python writes:

  logs/<tag>_*.dat          per-epoch PECANN logs (mu, lambda, constr, object, bar_v, av)
  timings/timing_<tag>.dat  epoch  interval_s  cum_s  ms_per_epoch  it_per_epoch  fev_per_epoch
  diag/accuracy_<tag>.dat   epoch  rel_l2_u  rel_l2_v  cum_s     (Erturk centreline, Re = 2500)
  diag/lbfgs_<tag>.dat      epoch  n_iter  n_eval  stepsize  loss  objective  max_constr  c_mass

How the time is measured:

1. Compilation. The first chunks compile the fused scan (a second-order AD graph
   with an inner while_loop) and can take minutes. WARMUP_CHUNKS chunks run
   untimed and are never folded into the per-epoch cost.
2. Synchronisation. JAX dispatch is asynchronous, so every interval is closed by
   jax.block_until_ready on the carry -- the analogue of cuda.synchronize().
3. Logging. Figures, checkpoints and field accuracy run once after training
   (post.py). The centreline accuracy and L-BFGS logs are written between
   chunks; their wall time is measured and subtracted from cum_s.

L-BFGS iterations and function evaluations per epoch are recorded next to the
time, because the cost of an epoch depends on how much inner-solve work it does.
"""

import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

from config import Config
from nis3d_jax.pecann_capu import init_pecann_state, make_optimizer, make_epoch_step
from physics import PDE_opt, boundary_opt, pressure_opt
from data import sampling
from nis3d_jax.networks import NavierStokesNet, stats
from tags import run_tag
from nis3d_jax.io_utils import (ensure_dirs, save_points, MetricWriter,
                                save_checkpoint, default_device)

WARMUP_CHUNKS = 2      # untimed; absorbs XLA compilation AND first-execution
                       # effects. Measured on CPU with RECORD_EVERY=4: chunk 1
                       # 10.65s (compile), chunk 2 10.40s, chunks 3+ ~0.65s.
                       # At RECORD_EVERY=100 this discards 200 of 100,000
                       # epochs. post.py additionally summarises only the last
                       # 20% of records, so the steady-state figure is robust
                       # to any residual start-up transient.
RECORD_EVERY = 100     # epochs per timed interval (= chunk_size)
ERTURK_RE_COL = 2      # column of erturku/v.txt holding Re=2500

_DIAG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "diagnostics")


def load_erturk(re_col=ERTURK_RE_COL):
    """Centerline query points and reference values, loaded once.

    Returns (XY_u, u_ref, XY_v, v_ref) with XY_u = (0.5, y_b), XY_v = (x_b, 0.5)
    -- the same points and columns diagnostics/eval_accuracy.erturk_norms uses.
    """
    du = np.loadtxt(os.path.join(_DIAG_DIR, "erturku.txt"))
    dv = np.loadtxt(os.path.join(_DIAG_DIR, "erturkv.txt"))
    y_b, x_b = du[:, 0:1], dv[:, 0:1]
    XY_u = np.concatenate([np.full_like(y_b, 0.5), y_b], 1)
    XY_v = np.concatenate([x_b, np.full_like(x_b, 0.5)], 1)
    return XY_u, du[:, re_col], XY_v, dv[:, re_col]


def rel_l2(pred, ref):
    pred, ref = np.asarray(pred).reshape(-1), np.asarray(ref).reshape(-1)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = default_device()
        self.nu = jnp.asarray(1.0 / cfg.Re, dtype=cfg.dtype)
        self.eta = jnp.asarray(cfg.eta_vec, dtype=cfg.dtype).reshape(-1, 1)
        ensure_dirs(cfg)

    def build_model(self):
        cs = stats(self.cfg.domain)
        return NavierStokesNet(
            layers=self.cfg.net_layers(),
            fourier_features=self.cfg.fourier_features,
            sigma=self.cfg.sigma,
            mean=tuple(cs[0, :].tolist()),
            stdev=tuple(cs[1, :].tolist()),
        )

    def init_variables(self, model, key):
        k_p, k_c = jax.random.split(key)
        return model.init({"params": k_p, "constants": k_c},
                          jnp.zeros((1, 2), dtype=self.cfg.dtype))

    def make_eval_fn(self, model, constants, XY_dm, XY_bc, XY_p):
        nu = self.nu
        apply_fn = model.apply

        def eval_fn(params, av):
            v = {"params": params, "constants": constants}
            mom_u2, mom_v2, div2, pp2, ent = PDE_opt(apply_fn, v, XY_dm, nu, av)
            ub2, vb2 = boundary_opt(apply_fn, v, XY_bc)
            pa2 = pressure_opt(apply_fn, v, XY_p)
            objective = pp2.mean()
            constr = jnp.stack([ub2.mean(), vb2.mean(), pa2.mean(),
                                div2.mean(), mom_u2.mean(), mom_v2.mean()]).reshape(-1, 1)
            return objective, constr, ent

        return eval_fn

    def run_trial(self, trial: int = 1):
        cfg = self.cfg
        # The three array tasks share logs/ and pic/, so every per-run file name
        # carries the point set, dom{n_dom}_bc{n_bc}; otherwise they overwrite each other.
        tag = run_tag(cfg.n_dom, cfg.n_bc, trial)   # trial > 1 appends _t{trial}
        key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed), trial)
        init_key, data_key = jax.random.split(key)

        model = self.build_model()
        variables = self.init_variables(model, init_key)
        params, constants = variables["params"], variables["constants"]
        n_par = sum(x.size for x in jax.tree.leaves(params))
        print(f"layers {cfg.net_layers()}  trainable params {n_par}")
        print(f"device {self.device}", flush=True)

        seed = int(jax.random.randint(data_key, (), 0, 2 ** 31 - 1))
        XY_dm, XY_bc = sampling(cfg.domain, cfg.n_dom, cfg.n_bc, seed=seed)
        save_points(XY_dm, XY_bc, tag, cfg)
        XY_p = jnp.asarray([[0.5, 0.5]], dtype=cfg.dtype)

        eval_fn = self.make_eval_fn(model, constants, XY_dm, XY_bc, XY_p)
        opt = make_optimizer(cfg)
        epoch_body = make_epoch_step(eval_fn, opt, self.eta, cfg, self.nu)
        run_chunk = jax.jit(lambda c, e: jax.lax.scan(epoch_body, c, e))

        av0 = jnp.asarray(5e-3 * (1.0 if cfg.artif_visc else 0.0), dtype=cfg.dtype)
        carry = (params, opt.init(params),
                 init_pecann_state(cfg.num_lambda, cfg.dtype),
                 av0, jnp.asarray(0.0, dtype=cfg.dtype))

        writer = MetricWriter(tag, cfg.out_dir)
        tpath = os.path.join("timings", f"timing_{tag}.dat")
        os.makedirs("timings", exist_ok=True)
        tf = open(tpath, "w")
        tf.write("# epoch  interval_s  cum_s  ms_per_epoch  it_per_epoch  fev_per_epoch\n")
        tf.flush()

        assert cfg.Re == 2500, f"ERTURK_RE_COL={ERTURK_RE_COL} is the Re=2500 column; cfg.Re={cfg.Re}"
        XY_u, u_ref, XY_v, v_ref = load_erturk()
        XY_u = jnp.asarray(XY_u, dtype=cfg.dtype)
        XY_v = jnp.asarray(XY_v, dtype=cfg.dtype)
        predict = jax.jit(lambda p, XY: model.apply({"params": p, "constants": constants}, XY))

        os.makedirs("diag", exist_ok=True)
        fa = open(os.path.join("diag", f"accuracy_{tag}.dat"), "w")
        fa.write("# epoch  rel_l2_u  rel_l2_v  cum_s\n")
        fl = open(os.path.join("diag", f"lbfgs_{tag}.dat"), "w")
        fl.write(f"# LBFGS max_iter={cfg.lbfgs_max_iter} max_eval={cfg.lbfgs_max_eval}\n")
        fl.write("# epoch  n_iter  n_eval  stepsize  loss  objective  max_constr  c_mass\n")
        fa.flush(); fl.flush()

        sync = lambda c: jax.block_until_ready(c)
        done, t0, t_last, n_chunks = 0, None, None, 0
        diag_s = 0.0      # supplementary-logging wall time since t0, removed from cum

        while done < cfg.epochs:
            n = min(RECORD_EVERY, cfg.epochs - done)
            epochs = jnp.arange(done + 1, done + n + 1, dtype=cfg.dtype)

            # ---- timed region: compute only ----
            tic = time.perf_counter()
            carry, logs = run_chunk(carry, epochs)
            sync(carry)
            toc = time.perf_counter()
            # ------------------------------------

            done += n
            n_chunks += 1

            h = jax.tree.map(lambda a: np.asarray(jax.device_get(a)), logs)
            writer.extend(h["epoch"], h["Mu"], h["Lambda"], h["constr"],
                          h["objective"], h["Bar_v"], h["av"])

            # ---- supplementary logging (untimed; its cost is subtracted) ----
            d_tic = time.perf_counter()
            c = np.asarray(h["constr"]).reshape(n, -1)       # c[:, 3] is C_Mass
            np.savetxt(fl, np.column_stack([
                np.asarray(h["epoch"]).reshape(-1), np.asarray(h["n_iter"]).reshape(-1),
                np.asarray(h["n_eval"]).reshape(-1), np.asarray(h["stepsize"]).reshape(-1),
                np.asarray(h["loss"]).reshape(-1), np.asarray(h["objective"]).reshape(-1),
                c.max(axis=1), c[:, 3]]),
                fmt=["%d", "%d", "%d", "%.6e", "%.8e", "%.8e", "%.8e", "%.8e"])
            fl.flush()
            ru = rel_l2(np.asarray(predict(carry[0], XY_u))[:, 0], u_ref)
            rv = rel_l2(np.asarray(predict(carry[0], XY_v))[:, 1], v_ref)
            # warm-up chunks have no stable time origin yet (t0 moves each one)
            cum_now = float("nan") if n_chunks <= WARMUP_CHUNKS else (toc - t0) - diag_s
            fa.write(f"{done} {ru:.8e} {rv:.8e} {cum_now:.4f}\n")
            fa.flush()
            d_dt = time.perf_counter() - d_tic
            if n_chunks > WARMUP_CHUNKS:
                diag_s += d_dt
            # ------------------------------------------------------------------

            if n_chunks <= WARMUP_CHUNKS:
                print(f"warm-up chunk {n_chunks}/{WARMUP_CHUNKS} ({n} epochs): "
                      f"{toc - tic:.2f}s -- excluded from timing", flush=True)
                t0 = t_last = toc
                diag_s = 0.0
                continue

            interval, cum = toc - tic, (toc - t0) - diag_s
            ms = interval / n * 1e3
            it = float(np.mean(h["n_iter"])); fev = float(np.mean(h["n_eval"]))
            tf.write(f"{done} {interval:.4f} {cum:.4f} {ms:.4f} {it:.3f} {fev:.3f}\n")
            tf.flush()
            if done % 5000 == 0:
                print(f"[{tag}] epoch {done}: {ms:.2f} ms/epoch "
                      f"| it/epoch {it:.1f} | fev/epoch {fev:.1f} "
                      f"| relL2 u/v {ru:.3e}/{rv:.3e} "
                      f"| cum {cum:.1f}s", flush=True)
            t_last = toc

        tf.close()
        fa.close()
        fl.close()
        variables = {"params": carry[0], "constants": constants}
        path = save_checkpoint(variables, tag, cfg)
        print(f"final checkpoint: {path}", flush=True)
        return variables

    def run(self):
        for trial in range(1, self.cfg.trials + 1):
            self.run_trial(trial)
