from dataclasses import dataclass
from typing import List
import torch


def grad(f, x):
    """d(sum f)/dx, keeping the graph so higher derivatives work."""
    return torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f),
                               create_graph=True, retain_graph=True)[0]


@dataclass
class BDF:
    """Discrete-time history for one step:  du_i/dt ≈ (a0 * u_i + h[i]) / dt."""
    a0: float
    dt: float
    h: List[torch.Tensor]        # one (N,1) tensor per velocity component, detached


def time_derivative(u_i, i, t, time, hist):
    if time == "steady":
        return 0.0
    if time == "spacetime":
        return grad(u_i, t)
    if time == "bdf":
        return (hist.a0 * u_i + hist.h[i]) / hist.dt
    raise ValueError(f"unknown time mode {time!r}")


def residuals(model, X, nu, nu_a=0.0, time="steady", t=None, hist=None, u_m=0.5):
    """Incompressible Navier-Stokes residuals.

    X    : list of SPATIAL coordinates [x, y] or [x, y, z], each (N,1), requires_grad=True
    time : "steady" | "spacetime" (t is a network input) | "bdf" (hist: BDF)
    Momentum uses the advective form u_j du_i/dx_j (Eq. (1a)).
    Returns raw (unsquared) residuals:
        F     : list of d momentum residuals, each (N,1)
        M     : continuity  (N,1)
        P     : pressure Poisson (N,1)
        r_inf : max |sum_i (u_i - u_m) F_i|, detached scalar (entropy indicator)
    """
    d = len(X)
    out = model(*X, t) if time == "spacetime" else model(*X)
    U = [out[:, i:i + 1] for i in range(d)]
    p = out[:, d:d + 1]

    dU = [[grad(U[i], X[j]) for j in range(d)] for i in range(d)]   # dU[i][j] = du_i/dx_j
    dp = [grad(p, X[j]) for j in range(d)]

    M = sum(dU[i][i] for i in range(d))

    F = []
    for i in range(d):
        conv = sum(dU[i][j] * U[j] for j in range(d))
        lap = sum(grad(dU[i][j], X[j]) for j in range(d))
        F.append(time_derivative(U[i], i, t, time, hist) + conv + dp[i] - (nu + nu_a) * lap)

    P = sum(grad(dp[j], X[j]) for j in range(d)) \
        + sum(dU[i][j] * dU[j][i] for i in range(d) for j in range(d))

    r = sum((U[i] - u_m) * F[i] for i in range(d))
    return F, M, P, r.abs().max().detach()
