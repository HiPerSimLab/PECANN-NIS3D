# PECANN-NIS3D

Code for the paper

> Q. Hu, I. Senocak, *A physics-constrained neural solver for incompressible flows without labeled data*,
> Computer Methods in Applied Mechanics and Engineering 464 (2027) 119611. https://doi.org/10.1016/j.cma.2026.119611

The neural solver trains a neural network on the incompressible form of the three-dimensional Navier-Stokes equations without labeled data as a constrained optimization problem:
the residual of the pressure-Poisson equation serves as the objective function. Continuity and momentum equations and the boundary conditions are
constraints of an augmented Lagrangian (PECANN framework with the constraint-adaptive penalty update (CAPU) algorithm). Each
example uses the settings of the paper; please see the paper for the set-ups and the discussion.
The code is released under the [MIT License](LICENSE).

<p align="center">
   <video src="cylinder_re100_hq.mp4" autoplay loop muted playsinline width="500"></video>
  
  [//]: #(<img src="assets/cylinder_re100.gif" width="600" alt="Vortex shedding behind a cylinder at Re 100: vorticity and lift coefficient">)
</p>

Unsteady flow past a cylinder at Reynolds number of 100 (from the paper): vorticity contours (top) and lift coefficient compared with
Ansys Fluent (bottom). Vortex shedding starts spontaneously without any external perturbations. The time coordinate for the Fluent results (blue labels) is
shifted by 41 dimensionless time units to align the two curves.

## Examples

| Case | Backend | Folder |
|---|---|---|
| Lid-driven cavity, Re = 2500 / 5000 / 7500 | PyTorch | [`pytorch/examples/lid_driven_cavity`](pytorch/examples/lid_driven_cavity) |
| Steady flow past a cylinder, Re=40 | PyTorch | [`pytorch/examples/cylinder_steady_re40`](pytorch/examples/cylinder_steady_re40) |
| Unsteady flow past a cylinder, Re=100 | PyTorch | [`pytorch/examples/cylinder_unsteady_re100`](pytorch/examples/cylinder_unsteady_re100) |
| 3D Beltrami flow (unsteady) | PyTorch | [`pytorch/examples/beltrami_3d`](pytorch/examples/beltrami_3d) |
| Backward-facing step, Re=800 | JAX | [`jax/examples/backward_facing_step_re800`](jax/examples/backward_facing_step_re800) |
| Lid-driven cavity | JAX | [`jax/examples/lid_driven_cavity`](jax/examples/lid_driven_cavity) |

`pytorch/` holds the solver used for the paper (package `nis3d`) and its examples; `jax/` holds the two
JAX cases (see [`jax/README.md`](jax/README.md)).

## Install (PyTorch)

```bash
git clone https://github.com/HiPerSimLab/PECANN-NIS3D.git
cd PECANN-NIS3D/pytorch
pip install -e .
```

This also installs [PECANN-CAPU](https://github.com/HiPerSimLab/PECANN-CAPU). A GPU is recommended; all
runs use float64.

## Run

Each example folder has a `main.py` (one run with the paper settings; the usage is at the top of the file),
a `run.slurm` (the paper's runs as Slurm jobs; add your partition/account) and a `postprocess.py` (figures
and the paper's numbers from a run folder). For example:

```bash
cd pytorch/examples/lid_driven_cavity
python main.py --trial 1                 # -> runs/re2500_pp_fourier_adaptive_t1/
python main.py --help                    # every setting can be changed from the command line
python postprocess.py runs/re2500_pp_fourier_adaptive_t1
```

Each run folder holds `manifest.json` (settings, versions, git commit), `logs/`, `pic/` and the checkpoints.

## Citations

```bibtex
@article{PECANN_NIS3D,
  title   = {A physics-constrained neural solver for incompressible flows without labeled data},
  author  = {Qifeng Hu and Inanc Senocak},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {464},
  pages   = {119611},
  year    = {2027},
  issn    = {0045-7825},
  doi     = {10.1016/j.cma.2026.119611},
  url     = {https://www.sciencedirect.com/science/article/pii/S0045782526008820}
}
@article{PECANN_CAPU,
title = {Conditionally adaptive augmented Lagrangian method for physics-informed learning of forward and inverse problems},
author = {Qifeng Hu and Shamsulhaq Basir and Inanc Senocak},
journal = {Computer Methods in Applied Mechanics and Engineering},
volume = {456},
pages = {118953},
year = {2026},
issn = {0045-7825},
doi = {https://doi.org/10.1016/j.cma.2026.118953},
url = {https://www.sciencedirect.com/science/article/pii/S0045782526002264}
}
@article{PECANN_DDM,
title = {Non-overlapping, Schwarz-type domain decomposition method for physics and equality constrained artificial neural networks},
author = {Qifeng Hu and Shamsulhaq Basir and Inanc Senocak},
journal = {Computer Methods in Applied Mechanics and Engineering},
volume = {436},
pages = {117706},
year = {2025},
issn = {0045-7825},
doi = {https://doi.org/10.1016/j.cma.2024.117706},
url = {https://www.sciencedirect.com/science/article/pii/S0045782524009605}
}
@article{PECANN,
title = {Physics and equality constrained artificial neural networks: Application to forward and inverse problems with multi-fidelity data fusion},
author = {Shamsulhaq Basir and Inanc Senocak},
journal = {Journal of Computational Physics},
volume = {463},
pages = {111301},
year = {2022},
issn = {0021-9991},
doi = {https://doi.org/10.1016/j.jcp.2022.111301},
url = {https://www.sciencedirect.com/science/article/pii/S0021999122003631}
}
```


