import torch


class NoViscosity:
    """nu_a = 0 throughout."""

    def __init__(self, device=None):
        self.value = torch.zeros((), dtype=torch.get_default_dtype(), device=device)

    def update(self, r_inf, epoch):
        pass


class LinearViscosity:
    """Linear entropy viscosity, as run in the paper (Sec. 2.3, Eq. (11)):
        nu_a(0) = beta * nu,   nu_a(e) = min(alpha * r_inf, nu_a(e-1))      (monotone, no cut-off)
    """

    def __init__(self, nu, beta=5.0, alpha=0.03, device=None):
        self.alpha = alpha
        self.value = torch.tensor(beta * nu, dtype=torch.get_default_dtype(), device=device)

    def update(self, r_inf, epoch):
        with torch.no_grad():
            self.value.copy_(torch.minimum(self.alpha * r_inf, self.value))


class AdaptiveVanishing:
    """Adaptive vanishing entropy viscosity (Sec. 2.3, Eq. (10)):
        kappa(e) = zeta * kappa(e-1) + (1 - zeta) * r_inf^2
        nu_a(e)  = min(sqrt(kappa(e)) / (1 - zeta^e) * r_inf, nu_a(e-1)),
                   set to 0 (for good) once it drops below cutoff_factor * nu
    """

    def __init__(self, nu, nu_a0=5e-3, zeta=0.99, cutoff_factor=0.25, kappa0=1.0, device=None):
        dtype = torch.get_default_dtype()
        self.nu, self.zeta, self.cutoff_factor = nu, zeta, cutoff_factor
        self.value = torch.tensor(nu_a0, dtype=dtype, device=device)
        self.kappa = torch.tensor(kappa0, dtype=dtype, device=device)

    def update(self, r_inf, epoch):
        z = self.zeta
        with torch.no_grad():
            self.kappa.mul_(z).add_((1 - z) * r_inf.pow(2))
            self.value.copy_(torch.minimum(torch.sqrt(self.kappa) / (1 - z ** epoch) * r_inf, self.value))
            self.value.copy_(torch.where(self.value < self.cutoff_factor * self.nu,
                                         torch.zeros_like(self.value), self.value))


def make_viscosity(kind, nu, device=None, **kw):
    """kind: "none" | "linear" | "adaptive"; kw are that class's parameters."""
    if kind == "none":
        return NoViscosity(device=device)
    if kind == "linear":
        return LinearViscosity(nu, device=device, **kw)
    if kind == "adaptive":
        return AdaptiveVanishing(nu, device=device, **kw)
    raise ValueError(f"unknown viscosity kind {kind!r}")
