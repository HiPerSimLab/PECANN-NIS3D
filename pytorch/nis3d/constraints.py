import torch

from .navier_stokes import grad


def _component(out, c):
    """Column c of the network output as (N,1); c may be negative (-1 = pressure)."""
    c = c % out.shape[1]
    return out[:, c:c + 1]


def dirichlet(model, X, targets):
    """Value constraints  out[:, c] - value  for every c in targets.

    X       : list of coordinate tensors (spatial, plus t last for space-time cases)
    targets : {component: value}, value a number or an (N,1) tensor
    returns : {component: (N,1) residual}
    """
    out = model(*X)
    return {c: _component(out, c) - v for c, v in targets.items()}


def neumann(model, X, comps, normal_dim):
    """Normal-derivative constraints  d out[:, c] / d X[normal_dim]  = 0  (axis-aligned boundaries)."""
    out = model(*X)
    return {c: grad(_component(out, c), X[normal_dim]) for c in comps}


def divergence(model, X):
    """div u at boundary / initial points. The velocity components are all outputs but the last (p)."""
    out = model(*X)
    d = out.shape[1] - 1
    return sum(grad(out[:, i:i + 1], X[i]) for i in range(d))


def mass_flow_rate(model, X_out, inflow, comp=0):
    """Global mass conservation  mean(u_out) - mean(u_in)  as a (1,1) residual.

    inflow is the PRESCRIBED inlet velocity (number or tensor on the inlet points), not the
    network's inlet value. With equally spaced inlet and outlet points over the same height H,
    this is Eq. (20) divided by H.
    """
    out = model(*X_out)
    inflow = torch.as_tensor(inflow, dtype=out.dtype, device=out.device)
    return (_component(out, comp).mean() - inflow.mean()).reshape(1, 1)
