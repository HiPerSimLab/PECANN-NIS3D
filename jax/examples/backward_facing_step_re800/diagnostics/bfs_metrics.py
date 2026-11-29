"""Diagnostics of a trained backward-facing-step network (Re = 800).

  * reattachment_points -- x1 (lower-wall reattach), x2/x3 (upper-wall
    separation/reattach). Bracket + bisection on du/dy at the wall.
  * profile_error       -- relative L2 error of u and v at a station,
    against a Gartling reference (.dat under diagnostics/reference_data/).
  * flux_balance        -- int u dy at several streamwise stations. Direct
    check of whether the outlet treatment is doing its job.

Everything is READ-only w.r.t. the model. Metric evaluation uses the same
``derivatives`` helper as the training residuals, so the derivatives probed
here are the same as those used to train.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp

from physics.residuals import derivatives


__all__ = [
    "load_reference", "reattachment_points", "profile_error",
    "flux_balance",
    "REF_DIR", "REFERENCE_STATIONS", "REFERENCE_SOURCES",
]


REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_data")

# Two sources: Gartling (1990), the reference for this problem (expansion
# ratio 2), and Erturk (2008) as a cross-reference, which also has x = 3.
REFERENCE_SOURCES = {
    "gartling": {
        7.0:  os.path.join(REF_DIR, "gartling_re800_x7.dat"),
        15.0: os.path.join(REF_DIR, "gartling_re800_x15.dat"),
    },
    "erturk": {
        # x = 3 comes from Erturk Table 2 (x/h = 6); it has no Gartling
        # counterpart, so it is the only reference available at that station.
        3.0:  os.path.join(REF_DIR, "erturk_re800_x3.dat"),
        7.0:  os.path.join(REF_DIR, "erturk_re800_x7.dat"),
        15.0: os.path.join(REF_DIR, "erturk_re800_x15.dat"),
    },
}
# Gartling's stations: the default reference.
REFERENCE_STATIONS = REFERENCE_SOURCES["gartling"]


def load_reference(station, source: str = "gartling"):
    """Return columns as numpy arrays for a station.

    source: "gartling" (default; 5 columns y,u,v,p,omega) or "erturk"
    (3 columns y,u,v -- pressure and omega not tabulated the same way).
    """
    if source not in REFERENCE_SOURCES:
        raise KeyError(f"source {source!r} not in {sorted(REFERENCE_SOURCES)}")
    path = REFERENCE_SOURCES[source].get(float(station))
    if path is None:
        raise KeyError(f"no {source} reference for x = {station}; have "
                       f"{sorted(REFERENCE_SOURCES[source])}")
    arr = np.loadtxt(path)
    out = {"y": arr[:, 0], "u": arr[:, 1], "v": arr[:, 2],
           "path": path, "source": source}
    if arr.shape[1] >= 5:
        out["p"] = arr[:, 3]
        out["omega"] = arr[:, 4]
    return out


# ---------------------------------------------------------- wall utilities --

def _u_and_uy_on_line(apply_fn, variables, x_arr, y_wall):
    """u and du/dy sampled at x_arr on the horizontal line y = y_wall."""
    XY = jnp.stack([jnp.asarray(x_arr, dtype=jnp.float64),
                    jnp.full_like(jnp.asarray(x_arr, dtype=jnp.float64), y_wall)],
                   axis=1)
    val, _, gy, _, _ = derivatives(apply_fn, variables, XY, order2=False)
    return np.asarray(val[:, 0]), np.asarray(gy[:, 0])


def _uy_at(apply_fn, variables, x, y_wall):
    XY = jnp.asarray([[float(x), float(y_wall)]])
    _, _, gy, _, _ = derivatives(apply_fn, variables, XY, order2=False)
    return float(gy[0, 0])


def _bisect_zero(fn, x_lo, x_hi, tol=1e-6, maxiter=60):
    """Standard bisection on scalar fn(x) between x_lo and x_hi. Assumes a
    single sign change in the bracket -- the coarse scan below chooses
    tight enough brackets that this holds."""
    f_lo = fn(x_lo)
    for _ in range(maxiter):
        x_mid = 0.5 * (x_lo + x_hi)
        f_mid = fn(x_mid)
        if (x_hi - x_lo) < tol:
            return x_mid
        if f_lo * f_mid <= 0.0:
            x_hi = x_mid
        else:
            x_lo, f_lo = x_mid, f_mid
    return 0.5 * (x_lo + x_hi)


def reattachment_points(model, variables, cfg,
                        n_scan=2000, x_start=None, wall_offset=0.0,
                        min_run=8, sign_frac=0.7):
    """Locate wall sign changes of du/dy on the bottom and top walls.

    Method: coarse uniform scan across x in [x_start, L_out - 1e-3],
    detect sign changes of du/dy, then bracketed bisection.

    Two filters, in order:
      1. Skip x < ``x_start`` (defaults to cfg.h = one step height).
         Physical rationale: at the step corner the BC transitions from
         prescribed inlet to no-slip in a single cell, and an
         un-converged network wiggles du/dy here on a scale unrelated to
         real reattachment. No BFS study reports x_1 < ~1, so skipping
         one step height loses no real signal.
      2. Require the flank on each side to be STRONGLY one-signed
         (majority fraction ``sign_frac``, default 0.7) and OPPOSITE-signed
         to the other flank. This alone kills noise wobble. An amplitude
         gate on top of it was eating the real crossings we care about
         (top-wall x2/x3 at Re=800, where |du/dy| is naturally small
         right around the smooth zero).

    ``min_run`` sets the flank window (samples per side). Default 8 gives
    a ~0.12-unit-of-x window at n_scan=2000, L_out=30.

    Returns dict:
      x1, x1_h            -- lower-wall reattachment (domain, step-height units)
      x2, x2_h, x3, x3_h  -- upper-wall separation, reattachment
      y_bot, y_top, x_start
    Any point not located returns None.
    """
    apply_fn = model.apply
    if x_start is None:
        x_start = cfg.h
    x_scan = np.linspace(x_start, cfg.L_out - 1e-3, n_scan)
    y_bot = -0.5 * cfg.H + wall_offset
    y_top = +0.5 * cfg.H - wall_offset

    _, uy_bot = _u_and_uy_on_line(apply_fn, variables, x_scan, y_bot)
    _, uy_top = _u_and_uy_on_line(apply_fn, variables, x_scan, y_top)

    def _find(uy, y_wall, want):
        s = np.sign(uy)
        raw = np.where(np.diff(s) != 0)[0]
        raw = [i for i in raw if s[i] != 0 or s[i + 1] != 0]

        good = []
        for i in raw:
            i_lo = max(0, i - min_run)
            i_hi = min(len(uy) - 1, i + 1 + min_run)
            left  = uy[i_lo:i + 1]
            right = uy[i + 1:i_hi + 1]
            if len(left) < 1 or len(right) < 1:
                continue
            left_net  = float(np.sign(left).sum())
            right_net = float(np.sign(right).sum())
            if (abs(left_net)  >= sign_frac * len(left)  and
                abs(right_net) >= sign_frac * len(right) and
                left_net * right_net < 0.0):
                good.append(i)

        # Fallback: no strict-signed crossing survived (noisy early-training
        # field). Take the raw crossings so the caller still sees SOMETHING.
        if not good:
            good = list(raw)

        if len(good) < want:
            return None
        i = good[want - 1]
        return _bisect_zero(lambda x: _uy_at(apply_fn, variables, x, y_wall),
                            float(x_scan[i]), float(x_scan[i + 1]))

    x1 = _find(uy_bot, y_bot, want=1)
    x2 = _find(uy_top, y_top, want=1)
    x3 = _find(uy_top, y_top, want=2)

    def _h(x): return None if x is None else float(x) / cfg.h
    return {
        "x1": x1, "x2": x2, "x3": x3,
        "x1_h": _h(x1), "x2_h": _h(x2), "x3_h": _h(x3),
        "y_bot": y_bot, "y_top": y_top,
        "x_start": float(x_start),
    }


# ----------------------------------------------------------- profile error --

def profile_error(model, variables, station, source: str = "gartling"):
    """Relative L2 error of u and v at x = station vs reference.

    Returns dict with:
        u_rel_l2, v_rel_l2 -- ||pred - ref||_2 / ||ref||_2
        u_pred, v_pred     -- predicted values at the reference y's
        y, u_ref, v_ref    -- reference columns
        station, source
    """
    ref = load_reference(station, source=source)
    y = ref["y"]
    XY = jnp.stack([jnp.full(y.shape, float(station), dtype=jnp.float64),
                    jnp.asarray(y, dtype=jnp.float64)], axis=1)
    out = np.asarray(model.apply(variables, XY))
    u_pred, v_pred = out[:, 0], out[:, 1]

    def _rel_l2(pred, refv):
        denom = float(np.sqrt(np.sum(refv ** 2)))
        if denom == 0.0:
            # Reference is all-zero (unusual). Report absolute L2 instead.
            return float(np.sqrt(np.sum((pred - refv) ** 2)))
        return float(np.sqrt(np.sum((pred - refv) ** 2)) / denom)

    return {
        "station": float(station),
        "source": source,
        "y": y,
        "u_pred": u_pred, "v_pred": v_pred,
        "u_ref": ref["u"], "v_ref": ref["v"],
        "u_rel_l2": _rel_l2(u_pred, ref["u"]),
        "v_rel_l2": _rel_l2(v_pred, ref["v"]),
    }


# ------------------------------------------------------------- flux balance --

def _cross_channel_flux(apply_fn, variables, x, y_min, y_max, n_y):
    y = np.linspace(y_min, y_max, n_y)
    XY = jnp.stack([jnp.full(y.shape, float(x), dtype=jnp.float64),
                    jnp.asarray(y, dtype=jnp.float64)], axis=1)
    u = np.asarray(apply_fn(variables, XY))[:, 0]
    return float(np.trapezoid(u, y))


def flux_balance(model, variables, cfg,
                 stations=(0.0, 3.0, 7.0, 15.0, None), n_y=401):
    """int u dy at each streamwise station. ``None`` in stations resolves
    to cfg.L_out. At x = 0 the integration is restricted to the inlet
    strip y in [0.5*H - h_inlet, 0.5*H]; everywhere else the full
    [-0.5*H, +0.5*H].

    The target flux is Q_true = u_bar * h_inlet = cfg.h_inlet = 0.5, since
    the prescribed inlet profile carries u_bar = 1.
    """
    apply_fn = model.apply
    Q_true = cfg.h_inlet          # u_bar = 1 by construction
    rows = []
    for x in stations:
        x_eff = cfg.L_out if x is None else float(x)
        if x_eff == 0.0:
            y_lo, y_hi = 0.5 * cfg.H - cfg.h_inlet, 0.5 * cfg.H
        else:
            y_lo, y_hi = -0.5 * cfg.H, 0.5 * cfg.H
        Q = _cross_channel_flux(apply_fn, variables, x_eff, y_lo, y_hi, n_y)
        rows.append({"x": x_eff, "Q": Q, "err_abs": Q - Q_true,
                     "err_rel": (Q - Q_true) / Q_true})
    return {"rows": rows, "Q_true": Q_true}
