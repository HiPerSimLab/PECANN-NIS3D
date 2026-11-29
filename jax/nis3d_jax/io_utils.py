"""Float64 switch, device pick, streaming metric logs and checkpoints.

The .dat column layouts are byte-compatible with the torch case so the existing
plotting / post-processing scripts work unchanged:

    {trial}_mu.dat      epoch  Mu[0..m-1]        (m = number of constraints)
    {trial}_lambda.dat  epoch  Lambda[0..m-1]
    {trial}_constr.dat  epoch  constr[0..m-1]
    {trial}_object.dat  epoch  objective
    {trial}_bar_v.dat   epoch  Bar_v[0..m-1]
    {trial}_av.dat      epoch  av

Difference from torch: torch accumulates every epoch in RAM and rewrites the
whole file at each disp2. Here the rows are appended incrementally, which keeps
memory flat over a 100k-epoch run and suits the chunked (fused) loop.
"""

import os
import pickle

import numpy as np
import jax
import jax.numpy as jnp


# ---------------------------------------------------------------- JAX helpers
def enable_x64():
    """Enable float64 globally. Must be called before any JAX array is created."""
    jax.config.update("jax_enable_x64", True)


def default_device():
    return jax.devices()[0]


def to_jax(arr, dtype=jnp.float64):
    return jnp.asarray(arr, dtype=dtype)


# ---------------------------------------------------------------- logs and checkpoints
_KEYS = ("mu", "lambda", "constr", "object", "bar_v", "av")


def ensure_dirs(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.model_dir, exist_ok=True)
    os.makedirs(cfg.pic_dir, exist_ok=True)


def save_points(xy_dm, xy_bc, trial: int, cfg):
    np.savetxt(os.path.join(cfg.out_dir, f"{trial}_dom.dat"),
               np.asarray(xy_dm), fmt="%.6e", delimiter=" ")
    np.savetxt(os.path.join(cfg.out_dir, f"{trial}_bc.dat"),
               np.asarray(xy_bc), fmt="%.6e", delimiter=" ")


class MetricWriter:
    """Streaming metric writer: rows go to disk as they arrive.

    Nothing is retained across calls -- each append/extend opens the file,
    writes the new rows, and closes. Memory is O(rows in the current call),
    not O(epochs), so a 100k-epoch run costs the same as a 100-epoch one.

    (The torch cases accumulate every epoch in RAM and rewrite the whole file
    at each disp2; that is what this deliberately does not do.)
    """

    def __init__(self, trial: int, out_dir: str):
        self.trial = trial
        self.out_dir = out_dir
        self._started = set()

    def _write(self, key, rows):
        path = os.path.join(self.out_dir, f"{self.trial}_{key}.dat")
        mode = "ab" if key in self._started else "wb"
        with open(path, mode) as fh:
            np.savetxt(fh, np.atleast_2d(rows), fmt="%.6e", delimiter=" ")
        self._started.add(key)

    def append(self, epoch, Mu, Lambda, constr, objective, Bar_v, av):
        """One epoch. Mu/Lambda/Bar_v are the state ENTERING this epoch;
        objective/constr come from the post-step evaluation (torch ordering)."""
        self.extend([epoch], Mu[None], Lambda[None], constr[None],
                    np.atleast_1d(objective), Bar_v[None], np.atleast_1d(av))

    def extend(self, epochs, Mu, Lambda, constr, objective, Bar_v, av):
        """A whole chunk as returned by lax.scan. Vectorised: one savetxt per
        quantity per chunk, no per-row Python concatenation."""
        e = np.asarray(epochs, dtype=np.float64).reshape(-1, 1)
        flat = lambda a: np.asarray(a, dtype=np.float64).reshape(e.shape[0], -1)
        for key, arr in (("mu", Mu), ("lambda", Lambda), ("constr", constr),
                         ("object", objective), ("bar_v", Bar_v), ("av", av)):
            self._write(key, np.concatenate([e, flat(arr)], axis=1))

    def flush(self):
        """No-op: rows are already on disk. Kept so callers need not change."""
        return


def save_checkpoint(variables, trial: int, cfg, tag: str = ""):
    """Pickle the full Flax variables pytree (params + constants) as numpy."""
    name = f"{cfg.make_method_name()}_{trial}{tag}.pkl"
    path = os.path.join(cfg.model_dir, name)
    with open(path, "wb") as fh:
        pickle.dump(jax.device_get(variables), fh)
    return path


def load_checkpoint(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
