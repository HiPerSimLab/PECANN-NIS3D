"""Collocation points for the backward-facing step: one uniform level (Sec. 3.3).

    interior   x in [0, L_out], y in [-H/2, H/2]   n_dom_l scrambled-Sobol points
    step face  x = 0,     -H/2 < y < 0             n_bc_stp points   (no slip)
    inlet      x = 0,     0 < y < H/2              n_bc_inl points   (Poiseuille profile)
    walls      y = +-H/2, 0 < x < L_out            n_bc_side points per wall, top then bottom
    outlet     x = L_out, -H/2 < y < H/2           n_bc_out points

Boundary points sit at the midpoints t_k = (k + 1/2)/n of n equal segments. The plain mean over the inlet
or the outlet is then the midpoint rule, mean(u) * length = integral of u dy to O(h^2), which is what the
mass flow rate constraint C_Q uses (physics.flux_residual). (Placing them at k/(n + 1) instead biases that
mean high by 1/(n + 1) for a profile that vanishes at both ends.)
"""
import warnings

import numpy as np
import jax.numpy as jnp
from scipy.stats import qmc


def _sobol(dim, n, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # scipy warns when n is not a power of 2
        return qmc.Sobol(d=dim, scramble=True, seed=seed).random(n)


def _midpoints(n, low, high):
    """n points at the midpoints of n equal segments of [low, high]."""
    t = (np.arange(n) + 0.5) / n
    return low + t * (high - low)


def sample_interior_points(domain, n_dom, seed=None):
    """Interior points on the full rectangle (convex, no mask)."""
    lo, hi = domain[0], domain[1]
    return _sobol(2, n_dom, seed) * (hi - lo) + lo


def sample_step_face_points(n_stp, cfg):
    """Step face: x = 0, y in [-H/2, H/2 - h_inlet] = [-0.5, 0]. No-slip wall."""
    y = _midpoints(n_stp, -0.5 * cfg.H, 0.5 * cfg.H - cfg.h_inlet)
    return np.stack([np.zeros_like(y), y], axis=1)


def sample_inlet_points(n_inl, cfg):
    """Inlet: x = 0, y in [H/2 - h_inlet, H/2] = [0, 0.5]. Velocity BC."""
    y = _midpoints(n_inl, 0.5 * cfg.H - cfg.h_inlet, 0.5 * cfg.H)
    return np.stack([np.zeros_like(y), y], axis=1)


def sample_outlet_points(domain, n_out):
    """Outlet: x = L_out, y in [-H/2, H/2]."""
    (_, y_min), (x_max, y_max) = domain[0], domain[1]
    y = _midpoints(n_out, y_min, y_max)
    return np.stack([np.full_like(y, x_max), y], axis=1)


def sample_side_wall_points(domain, n_side):
    """Top (y = +H/2) and bottom (y = -H/2) walls, n_side points each, stacked top then bottom."""
    (x_min, y_min), (x_max, y_max) = domain[0], domain[1]
    x = _midpoints(n_side, x_min, x_max)
    return np.concatenate([np.stack([x, np.full_like(x, y_max)], axis=1),
                           np.stack([x, np.full_like(x, y_min)], axis=1)], axis=0)


def sampling_spatio(cfg, seed=None):
    """(XY_dom, XY_stp, XY_inl, XY_side, XY_out) as float64 jnp arrays. Only the interior is random."""
    f = lambda a: jnp.asarray(a, dtype=jnp.float64)
    XY_dom = sample_interior_points(cfg.domain_spatio, cfg.n_dom_l, seed=seed)
    XY_stp = sample_step_face_points(cfg.n_bc_stp, cfg)
    XY_inl = sample_inlet_points(cfg.n_bc_inl, cfg)
    XY_side = sample_side_wall_points(cfg.domain_spatio, cfg.n_bc_side)
    XY_out = sample_outlet_points(cfg.domain_spatio, cfg.n_bc_out)
    return f(XY_dom), f(XY_stp), f(XY_inl), f(XY_side), f(XY_out)
