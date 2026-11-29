"""Unsteady 3D Beltrami flow: the case-specific part (exact solution, points, boundary and initial conditions)."""
import torch

from nis3d import constraints as cs
from nis3d import sampling as sp
from nis3d.problem import Problem


def exact(x, y, z, t, a=1.0, d=1.0):
    """Ethier & Steinman's solution, Eq. (22): returns u, v, w, p."""
    exp_ax = torch.exp(a * x)
    exp_ay = torch.exp(a * y)
    exp_az = torch.exp(a * z)
    exp_m_d2t = torch.exp(-d**2 * t)

    sin_ay_dz = torch.sin(a * y + d * z)
    cos_ay_dz = torch.cos(a * y + d * z)
    sin_ax_dy = torch.sin(a * x + d * y)
    cos_ax_dy = torch.cos(a * x + d * y)
    sin_az_dx = torch.sin(a * z + d * x)
    cos_az_dx = torch.cos(a * z + d * x)

    u = -a * (exp_ax * sin_ay_dz + exp_az * cos_ax_dy) * exp_m_d2t
    v = -a * (exp_ay * sin_az_dx + exp_ax * cos_ay_dz) * exp_m_d2t
    w = -a * (exp_az * sin_ax_dy + exp_ay * cos_az_dx) * exp_m_d2t

    term1 = torch.exp(2 * a * x)
    term2 = torch.exp(2 * a * y)
    term3 = torch.exp(2 * a * z)
    term4 = 2.0 * sin_ax_dy * cos_az_dx * torch.exp(a * (y + z))
    term5 = 2.0 * sin_ay_dz * cos_ax_dy * torch.exp(a * (z + x))
    term6 = 2.0 * sin_az_dx * cos_ay_dz * torch.exp(a * (x + y))
    exp_m2_d2t = torch.exp(-2 * d**2 * t)
    p = -0.5 * a**2 * (term1 + term2 + term3 + term4 + term5 + term6) * exp_m2_d2t
    return u, v, w, p


class BeltramiFlow(Problem):
    """Space-time box [-1, 1]^3 x [0, 1]. u, v, w, p are prescribed from the exact solution on the six
    faces (all times) and at t = 0. Continuity is enforced on interior points only."""
    dim, time = 3, "spacetime"

    def sample(self):
        c = self.cfg
        interior = sp.box(c.domain, c.n_interior)                       # drawn in the paper code's order:
        initial = sp.box(c.domain, c.n_initial)                         # interior, initial, faces
        initial[:, 3] = c.domain[0][3]                                  # t = t_min
        faces = sp.faces(c.domain, c.n_per_face, dims=(2, 0, 1))        # z, x, y faces; t free
        return {"interior": interior, "initial": initial, "boundary": torch.cat(list(faces.values()))}

    def solution(self, x, y, z, t):
        return [s.detach() for s in exact(x, y, z, t, self.cfg.a, self.cfg.d)]

    def boundary_terms(self, model, pts):
        terms = []
        for where, tag in (("boundary", "bc"), ("initial", "ic")):
            u, v, w, p = self.solution(*pts[where])
            r = cs.dirichlet(model, pts[where], {0: u, 1: v, 2: w, 3: p})
            terms += [(f"{c}_{tag}", r[i]) for i, c in enumerate("uvwp")]
        return terms
