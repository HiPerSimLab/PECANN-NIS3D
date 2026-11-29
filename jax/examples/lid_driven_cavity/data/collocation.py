"""Scrambled-Sobol collocation sampling.

Reproduces the torch ``data/collocation.py`` layout exactly, so that point sets
are directly comparable:

  * interior: one 2-D Sobol sequence, n_dom points over the domain box;
  * boundary: one *shared* 1-D Sobol engine drawn four times in the order
    top, right, bottom, left -- then concatenated in the order
    top, bottom, right, left. (torch draws and concatenates in those two
    different orders; it is replicated here rather than tidied, so the k-th row
    of the boundary set is the same point in both codes.)

torch uses ``torch.quasirandom.SobolEngine``; this uses ``scipy.stats.qmc``.
Both are scrambled Sobol, but the scrambling RNGs differ, so the point sets are
statistically equivalent rather than identical.

Unlike torch, no requires_grad flag is needed: differentiation is by
transformation (jax.jvp) rather than by tape.
"""

import warnings

import numpy as np
import jax.numpy as jnp
from scipy.stats import qmc


def _sobol(dim: int, n: int, seed):
    with warnings.catch_warnings():
        # scipy warns when n is not a power of two; torch's engine does not.
        warnings.simplefilter("ignore")
        return qmc.Sobol(d=dim, scramble=True, seed=seed).random(n)


def sample_collocation_points(domain: np.ndarray, n_dom: int, seed=None) -> np.ndarray:
    """(n_dom, 2) interior points."""
    lo, hi = domain[0], domain[1]
    return _sobol(2, n_dom, seed) * (hi - lo) + lo


def sample_boundary_points(domain: np.ndarray, n_bc: int, seed=None) -> np.ndarray:
    """(4 * n_bc, 2) boundary points, ordered top, bottom, right, left."""
    x_min, y_min = domain[0]
    x_max, y_max = domain[1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eng = qmc.Sobol(d=1, scramble=True, seed=seed)
        s_top    = eng.random(n_bc)[:, 0]
        s_right  = eng.random(n_bc)[:, 0]
        s_bottom = eng.random(n_bc)[:, 0]
        s_left   = eng.random(n_bc)[:, 0]

    top    = np.stack([s_top    * (x_max - x_min) + x_min, np.full(n_bc, y_max)], axis=1)
    bottom = np.stack([s_bottom * (x_max - x_min) + x_min, np.full(n_bc, y_min)], axis=1)
    right  = np.stack([np.full(n_bc, x_max), s_right * (y_max - y_min) + y_min], axis=1)
    left   = np.stack([np.full(n_bc, x_min), s_left  * (y_max - y_min) + y_min], axis=1)

    return np.concatenate([top, bottom, right, left], axis=0)


def sampling(domain: np.ndarray, n_dom: int, n_bc: int, seed=None):
    """Returns (XY_dom, XY_bc) as float64 jnp arrays."""
    xy_dm = sample_collocation_points(domain, n_dom, seed=seed)
    xy_bc = sample_boundary_points(domain, n_bc, seed=None if seed is None else seed + 1)
    return (jnp.asarray(xy_dm, dtype=jnp.float64),
            jnp.asarray(xy_bc, dtype=jnp.float64))
