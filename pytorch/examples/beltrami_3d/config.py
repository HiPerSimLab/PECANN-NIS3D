"""Unsteady 3D Beltrami flow (Sec. 3.4, Table 4, Figs. 13-14). Defaults reproduce the paper's setup:
Ethier & Steinman's exact solution (a = d = 1) at Re = 1 on [-1, 1]^3 x [0, 1], space-time network.

Every scalar field can be overridden from the command line, e.g.
    python main.py --trial 1 --epochs 20000 --lbfgs_start_epoch 5000
"""
import argparse
from dataclasses import dataclass, field, fields
from typing import Optional


@dataclass
class Config:
    # flow: exact solution Eq. (22)
    Re: int = 1                            # nu = 1/Re = 1, as in Ethier & Steinman
    a: float = 1.0
    d: float = 1.0
    domain: list = field(default_factory=lambda: [[-1.0, -1.0, -1.0, 0.0],
                                                  [1.0, 1.0, 1.0, 1.0]])   # columns x, y, z, t
    # collocation points (Sobol, space-time)
    n_interior: int = 10_000
    n_per_face: int = 1000                 # on each of the 6 faces, t free
    n_initial: int = 2000                  # at t = t_min
    # network
    n_hidden: int = 4
    width: int = 50
    fourier: bool = False                  # MLP (as NSFnets' 4 x 50); True = modified Fourier features
    sigma: float = 1.0
    # formulation
    formulation: str = "pressure_poisson"  # Eq. (23)
    eta: Optional[dict] = None             # None -> paper values (__post_init__)
    # entropy viscosity (not used at Re = 1)
    viscosity: str = "none"
    viscosity_params: Optional[dict] = None
    u_m: float = 0.5                       # reference velocity in r = (u - u_m)·F, Eq. (9); only logged here
    # optimization (CA-ALM settings omega, zeta, eps are pecann_capu's defaults)
    epochs: int = 40_000
    adam_lr: float = 1e-3
    lbfgs_start_epoch: Optional[int] = 10_000   # Adam for 10 000 epochs, then L-BFGS
    lbfgs_line_search: str = "strong_wolfe"
    early_stop: Optional[float] = None
    # evaluation (Table 4): uniform n_grid^3 spatial grid at n_times equally spaced instants
    n_grid: int = 101
    n_times: int = 9                       # t = 0, 0.125, ..., 1
    # bookkeeping
    seed: int = 0
    device: Optional[str] = None           # None -> cuda if available
    disp: int = 10
    disp2: int = 1000                      # flush logs, checkpoint, Table 4 errors every disp2 epochs
    plot_every: Optional[int] = None       # redraw the figures every plot_every epochs (a multiple of disp2);
                                           # None -> only at the end (postprocess.py draws them any time)

    def __post_init__(self):
        if self.eta is None:               # the paper code's order (boundary, continuity, momentum, initial)
            self.eta = {"u_bc": 1.0, "v_bc": 1.0, "w_bc": 1.0, "p_bc": 1.0, "div": 1.0,
                        "mom_u": 0.1, "mom_v": 0.1, "mom_w": 0.1,
                        "u_ic": 1.0, "v_ic": 1.0, "w_ic": 1.0, "p_ic": 1.0}
        if self.viscosity_params is None:
            self.viscosity_params = {}

    def run_name(self, trial):
        """Default run folder name, e.g. beltrami_re1_mlp_t1."""
        net = "fourier" if self.fourier else "mlp"
        return f"beltrami_re{self.Re}_{net}_t{trial}"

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
