"""nis3d: a physics-constrained neural solver for incompressible flows.

Conventions used in every module:
- A point set is a list of column tensors [x, y] / [x, y, z] / [x, y, z, t], each (N, 1).
- A network is called as model(*coords) and returns ONE tensor (N, d+1) = [u_1..u_d, p].
- Residual functions return raw residuals; squaring/averaging happens only in problem.py.
- Default dtype is float64.
"""
__version__ = "0.1.0"
