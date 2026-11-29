# JAX cases

The main solver of the paper is the PyTorch one in [`../pytorch`](../pytorch). This folder holds the two
cases that were run in JAX:

| Paper | Folder |
|---|---|
| Sec. 3.3, backward-facing step at Re 800 (Table 3, Figs. 10-12) | [`examples/backward_facing_step_re800`](examples/backward_facing_step_re800) |
| App. C, cost of the lid-driven cavity at Re 2500 (Fig. C.23) | [`examples/lid_driven_cavity`](examples/lid_driven_cavity) |

Both use the small package [`nis3d_jax`](nis3d_jax): the network with modified Fourier features, one
PECANN-CAPU epoch, and logging/checkpoint helpers. The training epochs run in chunks inside one compiled
`lax.scan`.

**L-BFGS.** The inner solve uses `optax.lbfgs`, set up to follow the defaults of `torch.optim.LBFGS`: at most
20 iterations and 25 function evaluations per epoch, history size 100, `tolerance_grad = 1e-7`,
`tolerance_change = 1e-9`, a strong-Wolfe line search (c1 = 1e-4, c2 = 0.9) starting from a unit step, and
the same five stopping tests. The line search itself is optax's zoom, not torch's cubic interpolation, so the
two take comparable but not identical steps.

## Install (Linux, CUDA 12)

```bash
cd PECANN-NIS3D/jax
pip install -r requirements.txt
pip install -e .
```

## Backward-facing step (Sec. 3.3)

```bash
cd examples/backward_facing_step_re800
python main.py --trial 1                     # one trial -> runs/L15_mdot_pgrad_t1/ (figures drawn at the end)
sbatch run.slurm                             # trials 1-5
python aggregate.py                          # Table 3: x1, x2, x3 as mean +- std over the trials
python main.py --trial 1 --outlet_mode full  # Fig. 12, third column (also: mdot_vgrad)
python main.py --trial 1 --L_out 8 --n_dom_l 32000 --n_bc_side 1092    # Fig. 12, L_out = 8
python main.py --trial 1 --L_out 12 --n_dom_l 48000 --n_bc_side 1638   # Fig. 12, L_out = 12
```

The pressure is anchored at p(0.5, 0.25) = 0, the location used for the paper's results.

## Lid-driven cavity (App. C)

```bash
cd examples/lid_driven_cavity
sbatch run.slurm             # three point sets, one array task each (use whole nodes for timing)
python plot_scaling.py       # Fig. C.23: wall time, centreline error and profiles
```

The PyTorch side of App. C is the cavity example in `../pytorch/examples/lid_driven_cavity`, run with
`--n_interior` and `--n_per_edge` set to the same point sets.
