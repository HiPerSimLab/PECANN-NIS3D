"""Settings of the App. C scaling study: the lid-driven cavity at Re = 2500 (Sec. 3.1) in JAX/Flax.

The physical and PECANN settings are those of the PyTorch cavity example; the L-BFGS block sets up
optax.lbfgs to follow torch.optim.LBFGS.
"""
from dataclasses import dataclass, field

import numpy as np
import jax.numpy as jnp


@dataclass
class Config:
    Re: int = 2500
    domain: np.ndarray = field(default_factory=lambda: np.array([[0.0, 0.0], [1.0, 1.0]], dtype=float))
    epochs: int = 100_000
    trials: int = 1

    # Network
    n_layers: int = 4
    neurons: int = 80
    out_dim: int = 3  # u, v, p
    fourier_features: bool = True
    sigma: float = 1.0

    # Artificial entropy viscosity
    artif_visc: bool = True

    # Collocation
    n_dom: int = 20_000
    n_bc: int = 256  # per side

    # ALM / CAPU params
    num_lambda: int = 6
    zeta: float = 0.99
    omega: float = 0.999
    eta_vec: tuple[float, ...] = (1.0, 1.0, 1e-1, 1.0, 1e-1, 1e-1)
    epsilon: float = 1e-16

    dtype: jnp.dtype = jnp.float64

    # ---------------- L-BFGS: optax.lbfgs set up like torch.optim.LBFGS ----------------
    # torch defaults: max_iter=20, history_size=100, tolerance_grad=1e-7,
    # tolerance_change=1e-9, max_eval = 1.25 * max_iter = 25, strong-Wolfe line search.
    lbfgs_max_iter: int = 20
    lbfgs_memory: int = 100            # optax's default is 10
    lbfgs_tol_grad: float = 1e-7
    lbfgs_tol_change: float = 1e-9
    lbfgs_linesearch_steps: int = 25
    lbfgs_max_eval: int = 25           # None disables the cap
    # torch starts every .step() with the trial step t = lr = 1; optax's zoom line search
    # defaults to "keep" (reuse the last accepted step), which can carry a collapsed step
    # into the next epoch and freeze training. "one" is torch's behaviour.
    lbfgs_initial_guess: str = "one"
    # optax's zoom adds a Hager-Zhang "approximate sufficient decrease" test that torch's
    # strong Wolfe does not have; None removes it.
    lbfgs_approx_dec_rtol: float | None = None
    # torch keeps the curvature pairs across .step() calls although the duals change the
    # objective; True (drop them every epoch) is available as an ablation.
    lbfgs_reset_each_epoch: bool = False

    seed: int = 0

    # Paths
    out_dir: str = "logs"
    model_dir: str = "logs"
    pic_dir: str = "pic"

    def make_method_name(self) -> str:
        return f"capu_lid_flow_Re{self.Re}_nn{self.n_layers}_{self.neurons}"

    def net_layers(self) -> list[int]:
        """[2, neurons+2, neurons, ..., out_dim] -- the modified Fourier layer
        carries the raw input alongside the projection, so the first hidden
        width is neurons+2 (matches the torch trainer)."""
        if self.fourier_features:
            return [2] + [self.neurons + 2] + [self.neurons] * (self.n_layers - 1) + [self.out_dim]
        return [2] + [self.neurons] * self.n_layers + [self.out_dim]
