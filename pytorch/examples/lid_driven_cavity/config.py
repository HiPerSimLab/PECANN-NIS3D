"""Lid-driven cavity (Sec. 3.1, App. A, B, D). Defaults reproduce the paper's Re = 2500 setup.

Every scalar field can be overridden from the command line, e.g.
    python main.py --trial 1 --Re 7500
    python main.py --trial 1 --formulation baseline --fourier False --viscosity linear
"""
import argparse
from dataclasses import dataclass, field, fields
from typing import Optional

# Erturk et al. (2005) centerline tables: column index of each Reynolds number
ERTURK_COLUMNS = {1000: 1, 2500: 2, 5000: 3, 7500: 4}


@dataclass
class Config:
    # flow
    Re: int = 2500
    domain: list = field(default_factory=lambda: [[0.0, 0.0], [1.0, 1.0]])
    lid_c0: float = 50.0                  # Eq. (17): u(x, 1) = 1 - cosh(c0 (x - 0.5)) / cosh(c0 / 2)
    # collocation points
    n_interior: int = 20_000
    n_per_edge: int = 256
    # network
    n_hidden: int = 4
    width: int = 80
    fourier: bool = True                  # modified Fourier features [cos, sin, x]; False = MLP
    sigma: float = 1.0
    # formulation
    formulation: str = "pressure_poisson"  # or "baseline" (Eq. (8))
    eta: Optional[dict] = None             # None -> paper values for the formulation (__post_init__)
    # entropy viscosity
    viscosity: str = "adaptive"            # or "linear", "none"
    viscosity_params: Optional[dict] = None  # None -> paper values for the kind (__post_init__)
    u_m: float = 0.5                       # reference velocity in the entropy residual r = (u - u_m)·F, Eq. (9)
    # optimization (CA-ALM settings omega, zeta, eps are pecann_capu's defaults)
    epochs: int = 100_000
    adam_lr: float = 1e-3
    lbfgs_start_epoch: Optional[int] = 0   # L-BFGS from the first epoch
    lbfgs_line_search: str = "strong_wolfe"
    early_stop: Optional[float] = None
    # bookkeeping
    seed: int = 0
    device: Optional[str] = None           # None -> cuda if available
    disp: int = 10
    disp2: int = 500                       # flush logs, checkpoint, Erturk error every disp2 epochs
    plot_every: Optional[int] = None       # redraw the figures every plot_every epochs (a multiple of disp2);
                                           # None -> only at the end (postprocess.py draws them any time)

    def __post_init__(self):
        if self.eta is None:
            if self.formulation == "pressure_poisson":
                self.eta = {"u_bc": 1.0, "v_bc": 1.0, "p_anchor": 0.1, "div": 1.0, "mom_u": 0.1, "mom_v": 0.1}
            else:                          # baseline: momentum is the objective; eta x 0.01 (84_5)
                self.eta = {"u_bc": 1e-2, "v_bc": 1e-2, "p_anchor": 1e-3, "div": 1e-2}
        if self.viscosity_params is None:
            self.viscosity_params = {
                "adaptive": {"nu_a0": 5e-3, "zeta": 0.99, "cutoff_factor": 0.25, "kappa0": 1.0},
                "linear": {"beta": 5.0, "alpha": 0.03},
                "none": {},
            }[self.viscosity]

    def run_name(self, trial):
        """Default run folder name, e.g. re2500_pp_fourier_adaptive_t1."""
        form = "pp" if self.formulation == "pressure_poisson" else "baseline"
        net = "fourier" if self.fourier else "mlp"
        return f"re{self.Re}_{form}_{net}_{self.viscosity}_t{trial}"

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
                 if getattr(args, f.name, None) is not None}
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
