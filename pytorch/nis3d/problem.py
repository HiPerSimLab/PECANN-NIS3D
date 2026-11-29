import torch

from .navier_stokes import residuals


def group_mean_square(terms):
    """terms: [(name, raw residual), ...]. Residuals sharing a name are concatenated (in list
    order) and then squared and averaged together. Returns {name: 0-d tensor}, first-seen order."""
    groups = {}
    for name, res in terms:
        groups.setdefault(name, []).append(res)
    return {n: (torch.cat(r, dim=0) if len(r) > 1 else r[0]).square().mean() for n, r in groups.items()}


class Problem:
    """Base class for one flow problem. A case subclasses it and provides

        dim                         spatial dimension, 2 or 3
        time                        "steady" | "spacetime" | "bdf"
        sample()                    {"interior": (N, k) tensor, "<boundary>": (M, k) tensor, ...}
        boundary_terms(model, pts)  [(name, raw residual), ...]

    Everything else is shared: residuals, grouping, objective and the constraint vector, whose
    order and eta values come from cfg.eta (an ordered dict {name: eta}).
    Interior terms are named "div" and "mom_u", "mom_v"(, "mom_w").
    """
    dim = 2
    time = "steady"

    def __init__(self, cfg):
        self.cfg = cfg

    def sample(self):
        raise NotImplementedError

    def boundary_terms(self, model, pts):
        raise NotImplementedError

    def momentum_names(self):
        return [f"mom_{c}" for c in "uvw"[:self.dim]]

    def eta(self, device=None):
        """cfg.eta values as the (m,1) tensor pecann_capu expects, in cfg.eta order."""
        return torch.tensor(list(self.cfg.eta.values()), dtype=torch.get_default_dtype(),
                            device=device).reshape(-1, 1)

    def evaluate(self, model, pts, nu, nu_a=0.0, hist=None):
        """Returns objective (0-d), constr (m,1) in cfg.eta order, r_inf (detached)."""
        cfg = self.cfg
        X, t = pts["interior"], None
        if self.time == "spacetime":
            X, t = X[:-1], X[-1]
        if len(X) != self.dim:
            raise ValueError(f"interior has {len(X)} spatial columns, problem dim is {self.dim}")
        F, M, P, r_inf = residuals(model, X, nu, nu_a, time=self.time, t=t, hist=hist,
                                   u_m=cfg.u_m)
        mom = self.momentum_names()
        losses = group_mean_square([("div", M), *zip(mom, F), *self.boundary_terms(model, pts)])

        if cfg.formulation == "pressure_poisson":
            objective = P.square().mean()
        elif cfg.formulation == "baseline":                    # Eq. (8): momentum as objective
            objective = sum(losses.pop(n) for n in mom)
        else:
            raise ValueError(f"unknown formulation {cfg.formulation!r}")

        if set(cfg.eta) != set(losses):
            raise ValueError(f"cfg.eta names {sorted(cfg.eta)} do not match the constraint terms "
                             f"{sorted(losses)}")
        constr = torch.stack([losses[n] for n in cfg.eta]).unsqueeze(-1)
        return objective, constr, r_inf
