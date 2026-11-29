"""Settings of the backward-facing step at Re = 800 (Sec. 3.3: Table 3, Figs. 10-12) in JAX/Flax.

Gartling's geometry: expansion ratio 2 and no upstream channel. The domain is [0, L_out] x [-H/2, H/2] with
H = 1; the inlet 0 < y < H/2 at x = 0 carries the Poiseuille profile u = 24 y (H/2 - y) (mean velocity 1),
and the step face -H/2 < y < 0 below it is a wall. Re = u_mean H / nu = 800.

Points (Sec. 3.3): 60 000 interior, 256 on the inlet, 256 on the step face, 512 on the outlet and 2048 on
each wall. The shorter channels of Fig. 12 used the same density: L_out = 8 with 32 000 interior and 1092
per wall, L_out = 12 with 48 000 and 1638.
"""
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import jax.numpy as jnp

# Constraints in the order of the constraint vector, with their eta. The outlet constraints follow the
# fixed ones; outlet_mode picks them (Fig. 12, third column). C_Q: global mass flow rate; C_Bp_x, C_Bu_x,
# C_Bv_x: zero x-derivative of p, u, v on the outlet.
BASE_NAMES = ("C_Fu", "C_Fv", "C_M", "C_Bu", "C_Bv", "C_p_an")
BASE_ETA = (1e-1, 1e-1, 1.0, 1.0, 1.0, 1e-1)
OUTLET_NAMES = {
    "mdot_pgrad": ("C_Q", "C_Bp_x"),                      # [C_mdot, C_B,pn]: Table 3, Figs. 10-11
    "mdot_vgrad": ("C_Q", "C_Bu_x", "C_Bv_x"),            # [C_mdot, C_B,un, C_B,vn]
    "full":       ("C_Q", "C_Bp_x", "C_Bu_x", "C_Bv_x"),  # all three Neumann conditions
}
OUTLET_MODES = tuple(OUTLET_NAMES)


@dataclass
class Config:
    Re: int = 800
    L_out: float = 15.0                     # outlet position (the step is at x = 0)
    H: float = 1.0                          # channel height behind the step
    outlet_mode: str = "mdot_pgrad"
    p_anchor_xy: Tuple[float, float] = (0.5, 0.25)    # p = 0 here

    # Network
    n_hidden: int = 3
    w_neurons: int = 60
    in_dim: int = 2   # x, y
    out_dim: int = 3  # u, v, p
    fourier_features: bool = True
    sigma: float = 1.0

    # Artificial entropy viscosity: off for this case
    artif_visc: bool = False

    # Collocation
    n_dom_l: int = 60_000                   # interior
    n_bc_side: int = 2048                   # per wall, top and bottom
    n_bc_inl: int = 256                     # inlet, x = 0, 0 < y < H/2
    n_bc_stp: int = 256                     # step face, x = 0, -H/2 < y < 0
    n_bc_out: int = 512                     # outlet, x = L_out

    # Training
    trials: int = 1
    epochs: int = 60_000
    chunk_size: int = 500                   # epochs per compiled lax.scan call
    eval_every: int = 500                   # keypoints x1, x2, x3 logged every eval_every epochs

    # ALM / CAPU
    zeta: float = 0.99
    omega: float = 0.999
    epsilon: float = 1e-16

    dtype: jnp.dtype = jnp.float64

    # ---------------- L-BFGS: optax.lbfgs set up like torch.optim.LBFGS (see the cavity config) ----
    lbfgs_max_iter: int = 20
    lbfgs_memory: int = 100
    lbfgs_tol_grad: float = 1e-7
    lbfgs_tol_change: float = 1e-9
    lbfgs_linesearch_steps: int = 25
    lbfgs_initial_guess: str = "one"
    lbfgs_max_eval: int = 25
    lbfgs_approx_dec_rtol: float | None = None
    lbfgs_reset_each_epoch: bool = False

    seed: int = 0

    # Paths
    out_dir: str = "logs"
    model_dir: str = "logs"
    pic_dir: str = "pic"

    # Derived in __post_init__
    h_inlet: float = field(init=False)      # inlet height  = H / 2
    h: float = field(init=False)            # step height   = H / 2
    domain_spatio: np.ndarray = field(init=False)
    constraint_names: Tuple[str, ...] = field(init=False)
    eta_vec: Tuple[float, ...] = field(init=False)
    num_lambda: int = field(init=False)

    def __post_init__(self):
        self.h_inlet = 0.5 * self.H
        self.h = self.H - self.h_inlet
        self.domain_spatio = np.array([[0.0, -0.5 * self.H], [self.L_out, 0.5 * self.H]], dtype=float)

        if self.outlet_mode not in OUTLET_NAMES:
            raise ValueError(f"outlet_mode {self.outlet_mode!r} not in {OUTLET_MODES}")
        outlet = OUTLET_NAMES[self.outlet_mode]
        self.constraint_names = BASE_NAMES + outlet
        self.eta_vec = BASE_ETA + (1.0,) * len(outlet)
        self.num_lambda = len(self.constraint_names)

        if not self.p_anchor_xy[0] < 0.9 * self.L_out:
            raise ValueError(f"p_anchor_xy = {self.p_anchor_xy} must lie upstream of 0.9 * L_out")

    @property
    def nu(self) -> float:
        """Kinematic viscosity, nu = 1/Re (u_mean = H = 1)."""
        return 1.0 / self.Re

    def make_method_name(self) -> str:
        return f"steady_bfs_Re{self.Re}_L{self.L_out:g}_{self.outlet_mode}_nn{self.n_hidden}_{self.w_neurons}"

    def net_layers(self) -> list[int]:
        """[2, neurons+2, neurons, ..., out_dim] with Fourier features (the modified Fourier layer carries
        the raw input alongside the projection), else [2, neurons, ..., out_dim]."""
        if self.fourier_features:
            return ([self.in_dim] + [self.w_neurons + self.in_dim]
                    + [self.w_neurons] * (self.n_hidden - 1) + [self.out_dim])
        return [self.in_dim] + [self.w_neurons] * self.n_hidden + [self.out_dim]
