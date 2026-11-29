import math
from typing import List

import numpy as np
import torch


class FourierFeatureLayer(torch.nn.Module):
    """Modified random-Fourier-feature layer.

    Carries the raw input in parallel with the [cos, sin] projection:
        out = [cos(2*pi*x@B), sin(2*pi*x@B), x]   -> width = output_dim + input_dim
    """
    def __init__(self, input_dim: int, output_dim: int, sigma: float = 1.0):
        super().__init__()
        self.B = torch.nn.Parameter(
            torch.randn(input_dim, output_dim // 2) * sigma, requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2 * torch.pi * torch.matmul(x, self.B)
        return torch.cat([torch.cos(proj), torch.sin(proj), x], dim=-1)


class NonLinearLayer(torch.nn.Module):
    def __init__(self, in_N: int, out_N: int):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_N, out_N), torch.nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def stats(domain_coords: np.ndarray) -> np.ndarray:
    coords_mean = (domain_coords[1, :] + domain_coords[0, :]) / 2
    coords_std = (domain_coords[1, :] - domain_coords[0, :]) / math.sqrt(12.0)
    return np.vstack((coords_mean, coords_std))


### Fully-Connected Feedforward Network ###
class FCNet(torch.nn.Module):
    def __init__(self, in_dim, out_dim, n_hidden, width, fourier=False, sigma=1.0, domain=None):
        super().__init__()
        dtype = torch.get_default_dtype()
        if domain is not None:
            domain_stats = stats(np.asarray(domain, dtype=float))
            mean = torch.as_tensor(domain_stats[0:1, :], dtype=dtype)    # (1, in_dim)
            stdev = torch.as_tensor(domain_stats[1:2, :], dtype=dtype)   # (1, in_dim)
        else:
            mean = torch.zeros(1, in_dim, dtype=dtype)
            stdev = torch.ones(1, in_dim, dtype=dtype)
        self.mean = torch.nn.Parameter(mean, requires_grad=False)
        self.stdev = torch.nn.Parameter(stdev, requires_grad=False)

        if fourier:
            assert width % 2 == 0, "Fourier features need an even width ([cos, sin] halves)"
            layers = [in_dim] + [width + in_dim] + [width] * (n_hidden - 1) + [out_dim]
        else:
            layers = [in_dim] + [width] * n_hidden + [out_dim]

        self.fourier = fourier

        modules: List[torch.nn.Module] = []
        if self.fourier:
            # output_dim = layers[1] - layers[0] so [cos, sin, raw_input] has width layers[1]
            modules.append(FourierFeatureLayer(layers[0], layers[1] - layers[0], sigma=sigma))
        else:
            modules.append(NonLinearLayer(layers[0], layers[1]))

        for i in range(1, len(layers) - 2):
            modules.append(NonLinearLayer(layers[i], layers[i + 1]))

        modules.append(torch.nn.Linear(layers[-2], layers[-1]))
        self.net = torch.nn.Sequential(*modules)

    def forward(self, *coords: torch.Tensor) -> torch.Tensor:
        """coords = (x, y) / (x, y, z) / (x, y, z, t), each (N, 1).  Returns (N, out_dim)."""
        data = torch.cat(coords, dim=1)
        data = (data - self.mean) / self.stdev
        return self.net(data)


def xavier_init(m: torch.nn.Module):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight.data)
        torch.nn.init.zeros_(m.bias)


def load_legacy_state_dict(model, path):
    """Load a checkpoint written by the paper-era code into an FCNet."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    new_sd = {}
    for key, value in sd.items():
        if key.startswith("_orig_mod."):            # saved from a torch.compile'd model
            key = key[len("_orig_mod."):]
        if key.startswith("in_norm."):              # Beltrami: in_norm.mean -> mean
            key = key[len("in_norm."):]
        new_sd[key] = value
    model.load_state_dict(new_sd, strict=True)
    return model
