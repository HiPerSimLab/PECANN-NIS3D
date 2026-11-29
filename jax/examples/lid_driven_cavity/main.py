"""App. C scaling study (JAX): lid-driven cavity at Re = 2500 with three point sets, 1e5 epochs each.

    python main.py          # the three point sets one after another
    sbatch run.slurm        # one array task per point set (0, 1, 2)

Each run trains with core.trainer (timings/, diag/, logs/) and is then post-processed once, outside
every timed interval (post.py: accuracy against Erturk et al. and the figures).
"""
from nis3d_jax.io_utils import enable_x64
enable_x64()

import os
import sys

from config import Config
from core import Trainer
from nis3d_jax.io_utils import ensure_dirs, default_device

# (n_dom, n_bc per side): the Sec. 3.1 set and its half and quarter
CONFIGS = [(5000, 64), (10000, 128), (20000, 256)]
BENCH_EPOCHS = 100_000


def make_cfg(n_dom, n_bc):
    cfg = Config()
    cfg.n_dom, cfg.n_bc = n_dom, n_bc
    cfg.epochs = BENCH_EPOCHS
    return cfg


def run_one(n_dom, n_bc):
    cfg = make_cfg(n_dom, n_bc)
    ensure_dirs(cfg)
    print(f"\n===== n_dom={n_dom}, n_bc={n_bc}, epochs={cfg.epochs} =====", flush=True)
    Trainer(cfg).run()
    print(f"\n--- post-processing dom{n_dom}_bc{n_bc} (untimed) ---", flush=True)
    import post
    post.post_one(n_dom, n_bc)


def main():
    print("device:", default_device(), flush=True)
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:
        i = int(task)
        if not 0 <= i < len(CONFIGS):
            sys.exit(f"SLURM_ARRAY_TASK_ID={i} out of range 0..{len(CONFIGS)-1}")
        n_dom, n_bc = CONFIGS[i]
        print(f"array task {i} -> (n_dom={n_dom}, n_bc={n_bc})", flush=True)
        run_one(n_dom, n_bc)
    else:
        for n_dom, n_bc in CONFIGS:
            run_one(n_dom, n_bc)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
