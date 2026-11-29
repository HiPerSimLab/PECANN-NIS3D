"""Unsteady flow past a circular cylinder: the case-specific part (points and boundary conditions)."""
import torch

from nis3d import constraints as cs
from nis3d import sampling as sp
from nis3d.problem import Problem

OVERSAMPLE = (1.5, 1.5, 2.0)        # points drawn per level / points kept outside the cylinder (paper code)


class UnsteadyCylinderFlow(Problem):
    """Cylinder of diameter D at the origin in a rectangular box, one network per time step (BDF, Eq. (24)).
    Inlet: uniform u = 1, v = 0; sides: symmetry (v = 0, du/dy = 0); cylinder: no slip; pressure anchored one
    diameter behind the inlet; outlet: global mass flow rate + zero normal pressure gradient.
    Continuity is enforced on interior points only."""
    dim, time = 2, "bdf"

    def sample(self):
        c = self.cfg
        levels = [(c.domain, c.n_domain, OVERSAMPLE[0]),           # whole domain
                  (c.wake_box, c.n_wake, OVERSAMPLE[1]),           # wake
                  (c.near_box, c.n_near, OVERSAMPLE[2])]           # around the cylinder
        F = sp.faces(c.domain, c.n_per_edge, mode="uniform")
        x_min = c.domain[0][0]
        return {"interior": sp.refined_box(levels, c.D),           # drawn in the paper code's order:
                "cylinder": sp.circle(c.D, c.n_cylinder),          # interior, cylinder (edges: no randomness)
                "inlet": F["x_min"], "outlet": F["x_max"],
                "sides": torch.cat([F["y_max"], F["y_min"]]),
                "anchor": torch.tensor([[x_min + c.D, 0.0]])}      # p(x_min + D, 0) = 0, Sec. 3.5

    def boundary_terms(self, model, pts):
        wall = cs.dirichlet(model, pts["cylinder"], {0: 0.0, 1: 0.0})
        inlet = cs.dirichlet(model, pts["inlet"], {0: 1.0, 1: 0.0})
        sides = cs.dirichlet(model, pts["sides"], {1: 0.0})
        anchor = cs.dirichlet(model, pts["anchor"], {-1: 0.0})
        dudy = cs.neumann(model, pts["sides"], [0], normal_dim=1)
        dpdx = cs.neumann(model, pts["outlet"], [-1], normal_dim=0)
        return [("u_bc", wall[0]), ("u_bc", inlet[0]),
                ("v_bc", wall[1]), ("v_bc", inlet[1]), ("v_bc", sides[1]),
                ("p_anchor", anchor[-1]), ("dudy_side", dudy[0]),
                ("mass_flow", cs.mass_flow_rate(model, pts["outlet"], 1.0)),   # mean(u_out) = 1
                ("dpdx_out", dpdx[-1])]
