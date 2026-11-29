"""Fully-connected Navier-Stokes network (u, v, p) with modified Fourier features (Flax).

Flax port of the torch ``NavierStokesNet``. Two deliberate differences:

1. The call signature takes a single (N, 2) array instead of two (N, 1)
   tensors. This keeps the network a clean R^2 -> R^3 map, which is what the
   forward-mode (JVP) derivative stack in each case's physics/residuals.py needs.

2. ``mean``/``stdev`` are stored in the "constants" collection, so they are
   saved with the checkpoint and reloaded with it -- the same guarantee the
   torch version gets from holding them as frozen ``nn.Parameter``s in the
   state_dict. The module attributes only seed them at init time.

Initialisation matches torch's ``xavier_init``: xavier-normal kernels, zero
biases. (torch stores Linear weights as (out, in) and Flax as (in, out); the
xavier gain sqrt(2/(fan_in+fan_out)) is symmetric, so the two give the same
distribution.)
"""

import math
from typing import Sequence, Tuple

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn


def stats(domain_coords: np.ndarray) -> np.ndarray:
    """Mean / std of a uniform distribution over the domain box (matches torch)."""
    coords_mean = (domain_coords[1, :] + domain_coords[0, :]) / 2
    coords_std = (domain_coords[1, :] - domain_coords[0, :]) / math.sqrt(12.0)
    return np.vstack((coords_mean, coords_std))


class ModifiedFourierFeatureLayer(nn.Module):
    """Modified random-Fourier-feature layer.

    Carries the raw input in parallel with the [cos, sin] projection:
        out = [cos(2*pi*x@B), sin(2*pi*x@B), x]   -> width = output_dim + input_dim

    B is a frozen (non-trained) random matrix, held in the "constants"
    collection so optimizers never see it -- the torch counterpart uses
    ``nn.Parameter(..., requires_grad=False)``.
    """
    input_dim: int
    output_dim: int
    sigma: float = 1.0

    @nn.compact
    def __call__(self, x):
        def init_B(key):
            return jax.random.normal(
                key, (self.input_dim, self.output_dim // 2), dtype=jnp.float64
            ) * self.sigma

        # make_rng is only valid during init (when the collection is mutable);
        # during apply the variable already exists and the key is ignored.
        init_key = (
            self.make_rng("constants")
            if self.is_mutable_collection("constants")
            else jax.random.PRNGKey(0)
        )
        B = self.variable("constants", "B", init_B, init_key).value
        proj = 2 * jnp.pi * (x @ B)
        return jnp.concatenate([jnp.cos(proj), jnp.sin(proj), x], axis=-1)


class NavierStokesNet(nn.Module):
    layers: Sequence[int]
    fourier_features: bool = True
    sigma: float = 1.0
    mean: Tuple[float, ...] = (0.5, 0.5)
    stdev: Tuple[float, ...] = (0.2886751345948129, 0.2886751345948129)

    @nn.compact
    def __call__(self, xy):
        """xy: (..., 2) -> (..., 3) giving (u, v, p)."""
        L = self.layers
        dense = lambda n: nn.Dense(
            n,
            param_dtype=jnp.float64,
            kernel_init=nn.initializers.xavier_normal(),
            bias_init=nn.initializers.zeros,
        )

        # Input normalisation. Held in "constants" (not "params") so it is
        # frozen w.r.t. the optimizer yet still travels with the checkpoint.
        mean = self.variable(
            "constants", "mean",
            lambda: jnp.asarray(self.mean, dtype=jnp.float64)).value
        stdev = self.variable(
            "constants", "stdev",
            lambda: jnp.asarray(self.stdev, dtype=jnp.float64)).value
        x = (xy - mean) / stdev

        if self.fourier_features:
            # output_dim = L[1] - L[0] so that [cos, sin, raw] has width L[1]
            x = ModifiedFourierFeatureLayer(L[0], L[1] - L[0], sigma=self.sigma)(x)
        else:
            x = jnp.tanh(dense(L[1])(x))

        for i in range(1, len(L) - 2):
            x = jnp.tanh(dense(L[i + 1])(x))

        return dense(L[-1])(x)


def split_uvp(out):
    """(N, 3) -> (u, v, p), each (N,). Convenience for callers that want the
    torch-style three-way split."""
    return out[..., 0], out[..., 1], out[..., 2]
