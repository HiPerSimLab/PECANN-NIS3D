"""Unsteady flow past a circular cylinder at Re = 100 (Sec. 3.5, Figs. 15-16). Defaults reproduce the paper's
setup: discrete-time marching with BDF2, dt = 0.25 up to t = 90, an MLP up to t = 30 and a modified Fourier
network after it, uniform inlet, outlet with global mass flow rate + zero normal pressure gradient.

Every scalar field can be overridden from the command line, e.g.
    python main.py --t_end 10                      # a short march
"""
import argparse
from dataclasses import dataclass, field, fields
from typing import Optional


@dataclass
class Config:
    # flow and geometry (cylinder of diameter D centered at the origin; distances from the center, in D)
    Re: int = 100
    D: float = 1.0
    upstream: float = 6.0
    downstream: float = 20.0
    lateral: float = 6.0
    # collocation points: three nested Sobol levels outside the cylinder (Sec. 3.5)
    n_domain: int = 5000                   # whole domain
    n_wake: int = 3000                     # wake box
    n_near: int = 2000                     # box around the cylinder
    wake_box: list = field(default_factory=lambda: [[-3.0, -3.0], [15.0, 3.0]])
    near_box: list = field(default_factory=lambda: [[-1.0, -1.0], [3.0, 1.0]])
    n_cylinder: int = 1000
    n_per_edge: int = 500                  # evenly spaced on each far-field edge
    # network: 4 x 60; the type and epoch budget per time step come from network_schedule
    n_hidden: int = 4
    width: int = 60
    sigma: float = 1.0                     # Fourier feature scale
    # time marching: (from t, network, max epochs per step); a new network type starts from a fresh init
    dt: float = 0.25
    t_end: float = 90.0
    network_schedule: list = field(default_factory=lambda: [[0.0, "mlp", 1000], [30.0, "fourier", 5000]])
    early_stop: Optional[float] = 1e-6     # next step once every constraint is below this (checked every disp)
    # formulation
    formulation: str = "pressure_poisson"  # Eq. (6)
    eta: Optional[dict] = None             # None -> paper values (__post_init__)
    # entropy viscosity (not used at Re = 100)
    viscosity: str = "none"
    viscosity_params: Optional[dict] = None
    u_m: float = 0.5                       # reference velocity in r = (u - u_m)·F, Eq. (9); only logged here
    # optimization (CA-ALM settings omega, zeta, eps are pecann_capu's defaults)
    adam_lr: float = 1e-3
    lbfgs_start_epoch: Optional[int] = 0   # L-BFGS from the first epoch of every step
    lbfgs_line_search: str = "strong_wolfe"
    # bookkeeping
    seed: int = 0
    device: Optional[str] = None           # None -> cuda if available
    disp: int = 10
    disp2: int = 200                       # flush logs and checkpoint every disp2 epochs within a step
    snapshot_every: Optional[float] = 5.0  # vorticity figure every snapshot_every time units; None -> only at the end
    # derived from D and the distances above (not a command-line flag)
    domain: list = field(init=False, default=None)

    def __post_init__(self):
        self.domain = [[-self.upstream * self.D, -self.lateral * self.D],
                       [self.downstream * self.D, self.lateral * self.D]]
        if self.eta is None:               # the paper code's order (same as Re 40 with mdot + dpdn)
            self.eta = {"u_bc": 1.0, "v_bc": 1.0, "p_anchor": 0.1, "div": 1.0,
                        "mom_u": 0.1, "mom_v": 0.1, "dudy_side": 1.0,
                        "mass_flow": 1.0, "dpdx_out": 1.0}
        if self.viscosity_params is None:
            self.viscosity_params = {}

    def run_name(self):
        """Default run folder name, e.g. re100_dt0.25_seed0."""
        return f"re{self.Re}_dt{self.dt:g}_seed{self.seed}"

    # ---------------------------------------------------------------- command line
    @classmethod
    def add_arguments(cls, parser):
        """One --flag per scalar field (dicts and lists are edited in this file)."""
        for f in fields(cls):
            if f.name in ("domain", "eta", "viscosity_params", "wake_box", "near_box", "network_schedule"):
                continue
            parser.add_argument(f"--{f.name}", type=_parser_for(f.type), default=None,
                                help=f"default: {f.default}")

    @classmethod
    def from_args(cls, args):
        given = {f.name: getattr(args, f.name) for f in fields(cls)
                 if f.init and getattr(args, f.name, None) is not None}
        return cls(**given)


def _parser_for(annotation):
    text = str(annotation)
    if "bool" in text:
        return lambda s: {"true": True, "false": False}[s.lower()]
    if "int" in text:
        return lambda s: None if s.lower() == "none" else int(float(s))
    if "float" in text:
        return lambda s: None if s.lower() == "none" else float(s)
    return lambda s: None if s.lower() == "none" else s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    Config.add_arguments(p)
    print(Config.from_args(p.parse_args()))
