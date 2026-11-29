# JAX cases

The main solver of the paper is the PyTorch one in [`../pytorch`](../pytorch). This folder holds the two
cases that were run in JAX:

| Case | Folder |
|---|---|
| Lid-driven cavity, Re 2500 | [`examples/lid_driven_cavity`](examples/lid_driven_cavity) |
| Backward-facing step, Re 800 | [`examples/backward_facing_step_re800`](examples/backward_facing_step_re800) |

Both use the small package [`nis3d_jax`](nis3d_jax): the network with modified Fourier features, one
PECANN-CAPU epoch, and logging/checkpoint helpers. The training epochs run in chunks inside one compiled
`lax.scan`.

## Install (Linux, CUDA 12)

```bash
cd PECANN-NIS3D/jax
pip install -r requirements.txt
pip install -e .
```

## L-BFGS: the same optimizer settings as PyTorch

For a fair comparison between the two frameworks, the inner solve uses `optax.lbfgs` set up to follow the
defaults of `torch.optim.LBFGS`:

- at most 20 iterations and 25 function evaluations per epoch, history size 100;
- `tolerance_grad = 1e-7`, `tolerance_change = 1e-9`, and the same five stopping tests;
- a strong-Wolfe line search (c1 = 1e-4, c2 = 0.9) starting from a unit step.

The line search itself is optax's zoom, not torch's cubic interpolation, so the two take comparable but not
identical steps.

## Lid-driven cavity

The same problem as the PyTorch cavity example, with 20000 interior points and 256 boundary points per edge,
trained for 1e5 epochs. JAX compiles the whole training step (the residuals with their nested derivatives, the
loss and its gradient, and the optimizer update), which removes most of the interpreter and kernel-launch
overhead of PyTorch without changing the algorithm. In the paper, this made the training roughly three to four
times faster than PyTorch on a single NVIDIA A100 node.

```bash
cd examples/lid_driven_cavity
python main.py --trial 1     # one trial
sbatch run.slurm             # trials 1-5 (use whole nodes for timing)
python post.py               # errors and timing of the five trials
```

## Backward-facing step

```bash
cd examples/backward_facing_step_re800
python main.py --trial 1                     # one trial -> runs/L15_mdot_pgrad_t1/ (figures drawn at the end)
sbatch run.slurm                             # trials 1-5
python aggregate.py                          # x1, x2, x3 as mean +- std over the trials
python main.py --trial 1 --outlet_mode full  # another outlet treatment (also: mdot_vgrad)
```

The default outlet treatment is the global mass flow rate with a zero pressure gradient, on a channel of
length 15. The pressure is anchored at p(0.5, 0.25) = 0.
