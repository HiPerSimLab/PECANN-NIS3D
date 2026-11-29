import os

import numpy as np
import torch


def _bounds(domain):
    d = torch.as_tensor(np.asarray(domain, dtype=float), dtype=torch.get_default_dtype())
    return d[0], d[1]


def sobol(n, dim):
    """n scrambled Sobol points in [0,1)^dim, shape (n, dim)."""
    return torch.quasirandom.SobolEngine(dimension=dim, scramble=True).draw(n, dtype=torch.get_default_dtype())


def box(domain, n):
    """n points in the box domain = [[lo...], [hi...]] (any dimension), shape (n, dim)."""
    lo, hi = _bounds(domain)
    return sobol(n, lo.numel()) * (hi - lo) + lo


def faces(domain, n, dims=None, mode="sobol"):
    """n points on each face  x_k = lo_k  and  x_k = hi_k  for k in dims.

    domain : box [[lo...], [hi...]]; columns not in dims (e.g. t) stay free.
    dims   : which coordinates have faces, in drawing order (default: all columns in order).
    mode   : "sobol"   one scrambled Sobol engine for all faces, fixed coordinate overwritten
             "uniform" evenly spaced on an open interval (2D edges only: one free coordinate)
    returns {"x_min": (n,dim), "x_max": ..., "y_min": ..., ...}
    """
    lo, hi = _bounds(domain)
    dim = lo.numel()
    dims = range(dim) if dims is None else dims
    names = "xyz"
    if mode == "sobol":
        eng = torch.quasirandom.SobolEngine(dimension=dim, scramble=True)
    elif mode != "uniform":
        raise ValueError(f"unknown face sampling mode {mode!r}")
    out = {}
    for k in dims:
        for side, val in (("min", lo[k]), ("max", hi[k])):
            if mode == "sobol":
                P = eng.draw(n, dtype=lo.dtype) * (hi - lo) + lo
            else:
                free = [j for j in range(dim) if j != k]
                if len(free) != 1:
                    raise ValueError("mode='uniform' needs exactly one free coordinate (2D edges)")
                s = torch.linspace(0, 1, steps=n + 2, dtype=lo.dtype)[1:-1]   # open interval
                P = torch.empty(n, dim, dtype=lo.dtype)
                P[:, free[0]] = s * (hi[free[0]] - lo[free[0]]) + lo[free[0]]
            P[:, k] = val
            out[f"{names[k]}_{side}"] = P
    return out


def circle(D, n, center=(0.0, 0.0)):
    """n points on the circle of diameter D (Sobol in the angle), shape (n, 2)."""
    theta = sobol(n, 1) * (2 * torch.pi)
    return torch.cat([torch.cos(theta) * D / 2 + center[0], torch.sin(theta) * D / 2 + center[1]], dim=1)


def outside_circle(P, D, center=(0.0, 0.0)):
    """Keep the rows of P (first two columns = x, y) with distance >= D/2 from center."""
    r2 = (P[:, 0] - center[0]) ** 2 + (P[:, 1] - center[1]) ** 2
    return P[r2 >= (D / 2) ** 2]


def refined_box(levels, D, center=(0.0, 0.0)):
    """Nested-box sampling outside a cylinder (Sec. 3.5).

    levels : [(domain, n, oversample), ...], e.g. whole domain, wake box, near-cylinder box.
    One 2D Sobol engine is shared by all levels. Each level draws int(oversample * n) points,
    drops those inside the cylinder and keeps the first n.
    """
    eng = torch.quasirandom.SobolEngine(dimension=2, scramble=True)
    parts = []
    for domain, n, oversample in levels:
        lo, hi = _bounds(domain)
        P = outside_circle(eng.draw(int(oversample * n), dtype=lo.dtype) * (hi - lo) + lo, D, center)
        if P.shape[0] < n:
            raise RuntimeError(f"only {P.shape[0]} of {n} points fell outside the cylinder; raise oversample")
        parts.append(P[:n])
    return torch.cat(parts, dim=0)


def as_columns(P, device=None):
    """(N, k) tensor -> list of k (N,1) leaf tensors with requires_grad=True."""
    P = P.to(device)
    return [P[:, i:i + 1].clone().requires_grad_(True) for i in range(P.shape[1])]


def save_points(points, out_dir):
    """points: {name: (N,k) tensor}. Writes <out_dir>/<name>.dat at full double precision."""
    os.makedirs(out_dir, exist_ok=True)
    for name, P in points.items():
        np.savetxt(os.path.join(out_dir, f"{name}.dat"), P.detach().cpu().numpy(), fmt="%.17e")


def load_points(out_dir, names):
    """Inverse of save_points: {name: (N,k) tensor} in the default dtype."""
    out = {}
    for name in names:
        arr = np.loadtxt(os.path.join(out_dir, f"{name}.dat"), ndmin=2)
        out[name] = torch.as_tensor(arr, dtype=torch.get_default_dtype())
    return out
