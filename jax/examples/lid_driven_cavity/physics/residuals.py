"""PDE and boundary residuals -- JAX port.

AD strategy differs from torch and this is the main performance change in the
port. The torch version builds the derivative stack with 12 reverse-mode
``torch.autograd.grad`` calls (reverse-over-reverse). Here the spatial input is
only 2-dimensional and the differentiation directions e1=(1,0), e2=(0,1) are
the *same at every collocation point*, so forward-over-forward is strictly
cheaper: nested ``jax.jvp`` on the full-batch network keeps every GEMM at
(N, 80) x (80, 80) -- no per-point batching, no vmap.

Measured on the 4x80 Fourier net at N=256, fp64: objective+gradient costs
~27 forward-pass-equivalents here vs ~57 for the torch formulation, in ~80
fused kernels vs ~5,000 aten op launches.

The momentum equations are in advective form, (u . grad) u + grad p - nu lap u,
as in the PyTorch solver and the backward-facing-step case.
"""

import math

import jax
import jax.numpy as jnp

__all__ = [
    "derivatives",
    "PDE_opt",
    "boundary_velocity",
    "boundary_opt",
    "pressure_opt",
]

C0_LID = 50.0   # lid-velocity regularisation constant (matches torch)


def _dir(g, e):
    """Directional-derivative operator: returns X -> d/de g(X)."""
    return lambda X: jax.jvp(g, (X,), (e,))[1]


def derivatives(apply_fn, variables, XY, order2: bool = True):
    """Value and spatial derivatives of (u, v, p) on a batch of points.

    XY: (N, 2). Returns (val, gx, gy, gxx, gyy), each (N, 3), columns ordered
    (u, v, p). With order2=False the second derivatives are None and only one
    JVP level is built.
    """
    f = lambda Z: apply_fn(variables, Z)
    e1 = jnp.zeros_like(XY).at[:, 0].set(1.0)
    e2 = jnp.zeros_like(XY).at[:, 1].set(1.0)

    fx, fy = _dir(f, e1), _dir(f, e2)
    val, gx, gy = f(XY), fx(XY), fy(XY)
    if not order2:
        return val, gx, gy, None, None
    return val, gx, gy, _dir(fx, e1)(XY), _dir(fy, e2)(XY)


def PDE_opt(apply_fn, variables, XY, nu, av):
    """Squared interior residuals + the Linf entropy indicator.

    Returns (mom_u_res2, mom_v_res2, div_res2, ppoisson_res2, entropy_linf),
    the first four of shape (N,).
    """
    val, gx, gy, gxx, gyy = derivatives(apply_fn, variables, XY)
    u, v = val[:, 0], val[:, 1]
    u_x, v_x, p_x = gx[:, 0], gx[:, 1], gx[:, 2]
    u_y, v_y, p_y = gy[:, 0], gy[:, 1], gy[:, 2]
    lap = gxx + gyy
    u_lap, v_lap, p_lap = lap[:, 0], lap[:, 1], lap[:, 2]

    # advective (non-conservative) form of the convection terms
    conv_x = u * u_x + v * u_y
    conv_y = u * v_x + v * v_y

    mom_u_res = conv_x + p_x - (nu + av) * u_lap
    mom_v_res = conv_y + p_y - (nu + av) * v_lap

    div_res2 = (u_x + v_y) ** 2
    ppoisson_res2 = (p_lap + u_x ** 2 + v_y ** 2 + 2.0 * v_x * u_y) ** 2

    # Entropy indicator -- feeds the artificial-viscosity update only, never
    # the gradient (torch calls .detach() here).
    entropy_res = (u - 0.5) * mom_u_res + (v - 0.5) * mom_v_res
    entropy_linf = jax.lax.stop_gradient(jnp.max(jnp.abs(entropy_res)))

    return mom_u_res ** 2, mom_v_res ** 2, div_res2, ppoisson_res2, entropy_linf


def boundary_velocity(XY, C0: float = C0_LID):
    """Lid-driven cavity BC: no-slip on all walls, regularised lid at y = 1."""
    x, y = XY[:, 0], XY[:, 1]
    u_lid = 1.0 - jnp.cosh(C0 * (x - 0.5)) / math.cosh(0.5 * C0)
    u_bc = jnp.where(y == 1.0, u_lid, 0.0)
    v_bc = jnp.zeros_like(u_bc)
    return u_bc, v_bc


def boundary_opt(apply_fn, variables, XY):
    """Squared boundary velocity residuals. Forward pass only -- no derivatives.

    The torch ``boundary_opt`` also returns a boundary divergence term, but the
    trainer's eval_fn discards it: the divergence-free constraint is built from
    the *interior* points (see the "interior-only divergence-free constraint"
    comment in the torch trainer). Computing it here would be dead work, so it
    is omitted; the objective and constraint vector are unchanged.
    """
    out = apply_fn(variables, XY)
    u, v = out[:, 0], out[:, 1]
    u_bc, v_bc = boundary_velocity(XY)
    return (u - u_bc) ** 2, (v - v_bc) ** 2


def pressure_opt(apply_fn, variables, XY):
    """Squared pressure at the anchor point(s). XY: (M, 2) -> (M,)."""
    return apply_fn(variables, XY)[:, 2] ** 2
