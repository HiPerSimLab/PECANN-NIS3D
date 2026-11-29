"""PDE and boundary residuals for the backward-facing step (Gartling 1990, Re = 800).

Derivatives use forward mode, as in the cavity case: the input is 2-D and the directions e1 = (1, 0),
e2 = (0, 1) are the same at every point, so nested jax.jvp on the full batch gives the first and second
derivatives at the cost of a few network evaluations.

The momentum equations are in advective form, (u . grad) u + grad p - nu lap u; the objective is the
pressure-Poisson residual. Residuals are returned raw (not squared); the trainer squares and averages them.
"""

import jax
import jax.numpy as jnp

__all__ = [
    "derivatives", "PDE_opt", "parabolic_inlet",
    "bc_no_slip_wall", "bc_velocity_inlet",
    "bc_neumann_outlet", "anchor_pressure", "boundary_opt",
    "flux_residual",
]


def _dir(g, e):
    """Directional-derivative operator: returns X -> d/de g(X)."""
    return lambda X: jax.jvp(g, (X,), (e,))[1]


def derivatives(apply_fn, variables, XY, order2: bool = True):
    """Value and spatial derivatives of (u, v, p). XY: (N, 2).

    Returns (val, gx, gy, gxx, gyy), each (N, 3) with columns (u, v, p).
    """
    f = lambda Z: apply_fn(variables, Z)
    e1 = jnp.zeros_like(XY).at[:, 0].set(1.0)
    e2 = jnp.zeros_like(XY).at[:, 1].set(1.0)

    fx, fy = _dir(f, e1), _dir(f, e2)
    val, gx, gy = f(XY), fx(XY), fy(XY)
    if not order2:
        return val, gx, gy, None, None
    return val, gx, gy, _dir(fx, e1)(XY), _dir(fy, e2)(XY)


# ---------------------------------------------------------------- interior --

def PDE_opt(apply_fn, variables, XY, nu, av):
    """Raw interior residuals + the Linf entropy indicator.

    Returns (mom_u_res, mom_v_res, div_res, ppoisson_res, entropy_linf),
    the first four of shape (N,).
    """
    val, gx, gy, gxx, gyy = derivatives(apply_fn, variables, XY)
    u, v = val[:, 0], val[:, 1]
    u_x, v_x, p_x = gx[:, 0], gx[:, 1], gx[:, 2]
    u_y, v_y, p_y = gy[:, 0], gy[:, 1], gy[:, 2]
    lap = gxx + gyy
    u_lap, v_lap, p_lap = lap[:, 0], lap[:, 1], lap[:, 2]

    nu_eff = nu + av

    # advective (non-conservative) form of the convection terms
    conv_x = u * u_x + v * u_y
    conv_y = u * v_x + v * v_y

    mom_u_res = conv_x + p_x - nu_eff * u_lap
    mom_v_res = conv_y + p_y - nu_eff * v_lap
    div_res = u_x + v_y
    ppoisson_res = p_lap + (u_x ** 2 + v_y ** 2 + 2.0 * u_y * v_x)

    entropy_res = (u - 0.5) * mom_u_res + (v - 0.5) * mom_v_res
    entropy_linf = jax.lax.stop_gradient(jnp.max(jnp.abs(entropy_res)))

    return mom_u_res, mom_v_res, div_res, ppoisson_res, entropy_linf


# -------------------------------------------------------------- boundaries --

def parabolic_inlet(XY, h_inlet: float = 0.5, y_top: float = 0.5):
    """Fully-developed parabolic inlet, sitting in the upper strip
    y in [y_top - h_inlet, y_top].

    The profile keeps u_bar = 1 (so Re = u_bar H / nu is the physical
    Reynolds number) for ANY h_inlet:
        u(y) = (6 / h_inlet^2) * (y - y_bot) * (y_top - y),
        y_bot = y_top - h_inlet.

    This gives u_max = 1.5 at the inlet centreline (regardless of
    h_inlet), matching Gartling's convention. Volumetric flux
    Q = u_bar * h_inlet = h_inlet.

    Defaults recover Gartling's exact expression u = 24 y (0.5 - y):
      h_inlet = 0.5, y_top = 0.5  ->  A = 6/0.25 = 24, y_bot = 0.
    """
    y = XY[:, 1]
    y_bot = y_top - h_inlet
    A = 6.0 / (h_inlet ** 2)
    u = A * (y - y_bot) * (y_top - y)
    v = jnp.zeros_like(y)
    return jax.lax.stop_gradient(u), jax.lax.stop_gradient(v)


def bc_no_slip_wall(apply_fn, variables, XY):
    """u = v = 0. Used for step face, top wall, and bottom wall. Forward pass
    only (continuity is enforced on the interior points only)."""
    out = apply_fn(variables, XY)
    return out[:, 0], out[:, 1]


def bc_velocity_inlet(apply_fn, variables, XY, h_inlet: float = 0.5,
                      y_top: float = 0.5):
    """Inlet: prescribed parabolic profile. Returns (res_u, res_v, u_in)."""
    out = apply_fn(variables, XY)
    u_in, v_in = parabolic_inlet(XY, h_inlet=h_inlet, y_top=y_top)
    return out[:, 0] - u_in, out[:, 1] - v_in, u_in


def bc_neumann_outlet(apply_fn, variables, XY):
    """Outlet: pull p_x, u, u_x, v_x. Only the subset the active outlet_mode
    needs is squared into a constraint; the caller decides which.
    """
    val, gx, _, _, _ = derivatives(apply_fn, variables, XY, order2=False)
    p_x = gx[:, 2]
    u = val[:, 0]
    u_x = gx[:, 0]
    v_x = gx[:, 1]
    return p_x, u, u_x, v_x


def anchor_pressure(apply_fn, variables, XY):
    """Pressure anchor: p = 0 at the anchor point(s)."""
    return apply_fn(variables, XY)[:, 2]


def flux_residual(u_in, u_out, height_in: float = 1.0,
                  height_out: float = 1.0):
    """Volumetric-flux mismatch: Q_out - Q_in.

    Each discrete average is multiplied by the length of its own boundary
    (inlet height_in = 0.5, outlet height_out = 1.0), so the flux balance
    holds across the expansion. Returns a scalar (not squared).
    """
    return u_out.mean() * height_out - u_in.mean() * height_in


def boundary_opt(apply_fn, variables, XY_stp, XY_inl, XY_side, XY_out, XY_p,
                 height_in: float = 0.5, height_out: float = 1.0,
                 y_top_inlet: float = 0.5):
    """All boundary raw residuals, returned as a dict.

    The ``res_u_bc`` / ``res_v_bc`` groups are CONCATENATED across boundaries
    before ``mean()`` in the trainer. That gives every collocation point equal
    weight, regardless of which group it came from (as opposed to giving every
    group equal weight, which is what taking group-wise means would do).

    Returns:
        res_u_bc : (N_inl + N_stp + N_side,) u-Dirichlet residual
        res_v_bc : (N_inl + N_stp + N_side,) v-Dirichlet residual
        p_anchor : (N_p,) pressure anchor
        p_x_out  : (N_out,) dp/dx at outlet
        u_x_out  : (N_out,) du/dx at outlet
        v_x_out  : (N_out,) dv/dx at outlet
        u_out    : (N_out,) u at outlet -- for the flux constraint
        u_in     : (N_inl,) u_target at inlet -- for the flux constraint
                            (this is the prescribed profile, not the net output)
        flux_res : scalar, Q_out - Q_in
    """
    u_stp,  v_stp  = bc_no_slip_wall(apply_fn, variables, XY_stp)
    u_side, v_side = bc_no_slip_wall(apply_fn, variables, XY_side)
    u_in_res, v_in_res, u_in = bc_velocity_inlet(
        apply_fn, variables, XY_inl,
        h_inlet=height_in, y_top=y_top_inlet)
    p_x_out, u_out, u_x_out, v_x_out = bc_neumann_outlet(apply_fn, variables, XY_out)
    p_anchor = anchor_pressure(apply_fn, variables, XY_p)

    res_u_bc = jnp.concatenate([u_in_res, u_stp, u_side])
    res_v_bc = jnp.concatenate([v_in_res, v_stp, v_side])
    flux_res = flux_residual(u_in, u_out, height_in=height_in,
                             height_out=height_out)

    return {
        "res_u_bc": res_u_bc,
        "res_v_bc": res_v_bc,
        "p_anchor": p_anchor,
        "p_x_out":  p_x_out,
        "u_x_out":  u_x_out,
        "v_x_out":  v_x_out,
        "u_out":    u_out,
        "u_in":     u_in,
        "flux_res": flux_res,
    }
