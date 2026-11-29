"""Steady flow past a circular cylinder at Re = 40 (Sec. 3.2, Tables 1-2). Defaults reproduce the paper's
setup with the recommended outlet treatment: global mass flow rate + zero normal pressure gradient.

Every scalar field can be overridden from the command line, e.g.
    python main.py --trial 1 --outlet dpdn+dudn+dvdn          # a Table 1 row
"""
import argparse
from dataclasses import dataclass, field, fields
from typing import Optional

# outlet options (Table 1) -> constraint name; also the order of these constraints in eta
OUTLET_TERMS = {"mdot": "mass_flow", "dpdn": "dpdx_out", "dudn": "dudx_out", "dvdn": "dvdx_out"}


@dataclass
class Config:
    # flow and geometry (cylinder of diameter D centered at the origin)
    Re: int = 40
    D: float = 1.0
    upstream: float = 12.0                 # distance from the cylinder surface to the inlet, in D
    downstream: float = 12.0               # ... to the outlet
    lateral: float = 12.0                  # ... to each side
    inlet: str = "potential"               # potential-flow profile, or "uniform"
    outlet: str = "mdot+dpdn"              # any of mdot, dpdn, dudn, dvdn joined by "+" (Table 1)
    # collocation points
    n_interior: int = 30_000               # drawn in the box; points inside the cylinder are dropped
    n_cylinder: int = 512
    n_per_edge: int = 1024                 # evenly spaced on each far-field edge
    # network
    n_hidden: int = 3
    width: int = 60
    fourier: bool = False                  # MLP; True = modified Fourier features [cos, sin, x]
    sigma: float = 1.0
    # formulation
    formulation: str = "pressure_poisson"  # Eq. (6); the baseline (Eq. (8)) is studied on the cavity only
    eta: Optional[dict] = None             # None -> paper values for the chosen outlet (__post_init__)
    # entropy viscosity (not used at Re = 40)
    viscosity: str = "none"
    viscosity_params: Optional[dict] = None
    u_m: float = 0.5                       # reference velocity in r = (u - u_m)·F, Eq. (9); only logged here
    # optimization (CA-ALM settings omega, zeta, eps are pecann_capu's defaults)
    epochs: int = 20_000
    adam_lr: float = 1e-3
    lbfgs_start_epoch: Optional[int] = 0   # L-BFGS from the first epoch
    lbfgs_line_search: str = "strong_wolfe"
    early_stop: Optional[float] = None
    # bookkeeping
    seed: int = 0
    device: Optional[str] = None           # None -> cuda if available
    disp: int = 10
    disp2: int = 500                       # flush logs, checkpoint, force coefficients every disp2 epochs
    plot_every: Optional[int] = None       # redraw the figures every plot_every epochs (a multiple of disp2);
                                           # None -> only at the end (postprocess.py draws them any time)
    # derived from D and the distances above (not a command-line flag)
    domain: list = field(init=False, default=None)

    def __post_init__(self):
        r = 0.5 * self.D
        self.domain = [[-r - self.upstream * self.D, -r - self.lateral * self.D],
                       [r + self.downstream * self.D, r + self.lateral * self.D]]
        if self.eta is None:
            self.eta = {"u_bc": 1.0, "v_bc": 1.0, "p_anchor": 0.1, "div": 1.0,
                        "mom_u": 0.1, "mom_v": 0.1, "dudy_side": 1.0}
            self.eta.update({OUTLET_TERMS[k]: 1.0 for k in OUTLET_TERMS if k in self.outlet_options()})
        if self.viscosity_params is None:
            self.viscosity_params = {}

    def outlet_options(self):
        opts = self.outlet.split("+")
        bad = [o for o in opts if o not in OUTLET_TERMS]
        if bad:
            raise ValueError(f"unknown outlet option(s) {bad}; choose from {list(OUTLET_TERMS)}")
        return opts

    def run_name(self, trial):
        """Default run folder name, e.g. re40_mdot_dpdn_mlp_t1."""
        net = "fourier" if self.fourier else "mlp"
        return f"re{self.Re}_{self.outlet.replace('+', '_')}_{net}_t{trial}"

    # ---------------------------------------------------------------- command line
    @classmethod
    def add_arguments(cls, parser):
        """One --flag per scalar field (dicts and lists are edited in this file)."""
        for f in fields(cls):
            if f.name in ("domain", "eta", "viscosity_params"):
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
