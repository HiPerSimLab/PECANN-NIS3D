import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def make_run_dir(root, run_name, overwrite=False):
    """Create <root>/<run_name>/{logs,pic,ckpt}. Refuses to reuse an existing folder unless overwrite."""
    run_dir = Path(root) / run_name
    if run_dir.exists() and not overwrite:
        raise FileExistsError(f"{run_dir} already exists; choose another --run-name or pass --overwrite")
    for sub in ("logs", "pic", "ckpt"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.tolist()
    if isinstance(x, (torch.dtype, torch.device, Path)):
        return str(x)
    return repr(x)


def _git_commit():
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:
        return None


def write_manifest(run_dir, cfg, **extra):
    """manifest.json: full config, versions, git commit, Slurm ids, start time (+ anything in extra)."""
    config = asdict(cfg) if is_dataclass(cfg) else dict(vars(cfg))
    manifest = {
        "config": config,
        "command": " ".join(sys.argv),
        "git_commit": _git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "start_time": datetime.now().isoformat(timespec="seconds"),
        "end_time": None,
        "status": "running",
    }
    manifest.update(extra)
    path = Path(run_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=_jsonable))
    return manifest


def update_manifest(run_dir, **fields):
    path = Path(run_dir) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(fields)
    path.write_text(json.dumps(manifest, indent=2, default=_jsonable))
    return manifest


class MetricLog:
    """Per-epoch histories, buffered in memory and appended to logs/<trial>_<name>.dat.

    Each row is "epoch value(s)" in %.6e, the format of the paper-era logs. flush() appends and
    clears the buffers, so memory stays flat and a killed job leaves usable logs behind.
    """

    def __init__(self, logs_dir, trial):
        self.logs_dir, self.trial = Path(logs_dir), trial
        self.rows = {}
        self.started = set()

    def append(self, epoch, **values):
        for name, v in values.items():
            v = v.detach().cpu().numpy().ravel() if isinstance(v, torch.Tensor) else np.ravel(v)
            self.rows.setdefault(name, []).append(np.concatenate(([epoch], v.astype(np.float64))))

    def flush(self):
        for name, rows in self.rows.items():
            if not rows:
                continue
            mode = "ab" if name in self.started else "wb"
            with open(self.logs_dir / f"{self.trial}_{name}.dat", mode) as f:
                np.savetxt(f, np.asarray(rows), fmt="%.6e", delimiter=" ")
            self.started.add(name)
            rows.clear()
