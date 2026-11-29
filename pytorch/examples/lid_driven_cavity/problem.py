"""Lid-driven cavity: the case-specific part (points and boundary conditions)."""
import math

import torch

from nis3d import constraints as cs
from nis3d import sampling as sp
from nis3d.problem import Problem


class LidDrivenCavity(Problem):
    """Unit square, no-slip walls, regularized moving lid (Eq. (17)), pressure anchored at the center.
    Continuity is enforced on interior points only."""
    dim, time = 2, "steady"

    def sample(self):
        c = self.cfg
        F = sp.faces(c.domain, c.n_per_edge)
        x_mid = 0.5 * (c.domain[0][0] + c.domain[1][0])
        y_mid = 0.5 * (c.domain[0][1] + c.domain[1][1])
        return {"interior": sp.box(c.domain, c.n_interior),
                "walls": torch.cat([F["y_max"], F["y_min"], F["x_max"], F["x_min"]]),
                "anchor": torch.tensor([[x_mid, y_mid]])}

    def lid_velocity(self, x, y):
        """u on the walls: Eq. (17) on the lid y = y_max, zero elsewhere."""
        c0, y_lid = self.cfg.lid_c0, self.cfg.domain[1][1]
        u_lid = 1 - torch.cosh(c0 * (x - 0.5)) / math.cosh(0.5 * c0)
        return torch.where(y == y_lid, u_lid, torch.zeros_like(x)).detach()

    def boundary_terms(self, model, pts):
        walls = cs.dirichlet(model, pts["walls"], {0: self.lid_velocity(*pts["walls"]), 1: 0.0})
        anchor = cs.dirichlet(model, pts["anchor"], {-1: 0.0})
        return [("u_bc", walls[0]), ("v_bc", walls[1]), ("p_anchor", anchor[-1])]
