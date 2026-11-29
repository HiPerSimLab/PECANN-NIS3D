"""nis3d_jax: the parts shared by the two JAX cases (App. C scaling study, backward-facing step).

- networks.py     NavierStokesNet (Flax) with the modified Fourier feature layer
- pecann_capu.py  one PECANN-CAPU epoch: augmented Lagrangian, CAPU dual update, entropy viscosity,
                  and an optax L-BFGS inner solve set up like torch.optim.LBFGS
- io_utils.py     float64 switch, streaming metric logs, checkpoints

Call io_utils.enable_x64() before any JAX array is created (the first lines of every entry script).
"""
__version__ = "0.1.0"
