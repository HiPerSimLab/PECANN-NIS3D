"""Steady flow past a circular cylinder: the case-specific part (points and boundary conditions)."""
import torch

from nis3d import constraints as cs
from nis3d import sampling as sp
from nis3d.problem import Problem


class CylinderFlow(Problem):
    """Cylinder of diameter D at the origin in a rectangular box. Inlet: prescribed velocity; sides:
    symmetry (v = 0, du/dy = 0); cylinder: no slip; pressure anchored one diameter behind the inlet;
    outlet: the options in cfg.outlet (Table 1). Continuity is enforced on interior points only."""
    dim, time = 2, "steady"

    def sample(self):
        c = self.cfg
        F = sp.faces(c.domain, c.n_per_edge, mode="uniform")
        x_min = c.domain[0][0]
        return {"interior": sp.outside_circle(sp.box(c.domain, c.n_interior), c.D),
                "cylinder": sp.circle(c.D, c.n_cylinder),
                "inlet": F["x_min"], "outlet": F["x_max"],
                "sides": torch.cat([F["y_max"], F["y_min"]]),
                "anchor": torch.tensor([[x_min + c.D, 0.0]])}          # p(x_min + D, 0) = 0, Sec. 3.2

    def inflow(self, x, y):
        """Inlet velocity: potential-flow profile (unit free stream), or uniform."""
        if self.cfg.inlet == "uniform":
            return torch.ones_like(x), torch.zeros_like(x)
        a = 1. ** 2 / (x ** 2 + y ** 2)
        theta = torch.atan2(y, x)
        return (1 - a * torch.cos(2 * theta)).detach(), (-a * torch.sin(2 * theta)).detach()

    def boundary_terms(self, model, pts):
        u_in, v_in = self.inflow(*pts["inlet"])
        wall = cs.dirichlet(model, pts["cylinder"], {0: 0.0, 1: 0.0})
        inlet = cs.dirichlet(model, pts["inlet"], {0: u_in, 1: v_in})
        sides = cs.dirichlet(model, pts["sides"], {1: 0.0})
        anchor = cs.dirichlet(model, pts["anchor"], {-1: 0.0})
        dudy = cs.neumann(model, pts["sides"], [0], normal_dim=1)
        terms = [("u_bc", wall[0]), ("u_bc", inlet[0]),
                 ("v_bc", wall[1]), ("v_bc", inlet[1]), ("v_bc", sides[1]),
                 ("p_anchor", anchor[-1]), ("dudy_side", dudy[0])]

        # outlet (Table 1): global mass flow rate and/or zero normal derivatives of u, v, p
        options = self.cfg.outlet_options()
        if "mdot" in options:
            terms.append(("mass_flow", cs.mass_flow_rate(model, pts["outlet"], u_in)))
        comps = {"dudn": 0, "dvdn": 1, "dpdn": -1}
        wanted = [c for o, c in comps.items() if o in options]
        if wanted:
            grads = cs.neumann(model, pts["outlet"], wanted, normal_dim=0)
            names = {0: "dudx_out", 1: "dvdx_out", -1: "dpdx_out"}
            terms += [(names[c], grads[c]) for c in wanted]
        return terms
