"""Draw every figure of a trial from its checkpoint and logs, without training (finished or still running).

    python postprocess.py runs/re2500_pp_fourier_adaptive_t1              # into the run's pic/
    python postprocess.py runs/re2500_pp_fourier_adaptive_t1 --out tmp/   # somewhere else
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch

from config import ERTURK_COLUMNS, Config
from diagnostics import draw_all, erturk_errors
from nis3d.networks import FCNet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="a run folder, e.g. runs/re2500_pp_fourier_adaptive_t1")
    parser.add_argument("--out", default=None, help="output folder (default: <run_dir>/pic)")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    run = Path(args.run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    saved = manifest["config"]                                         # the run's own settings
    cfg = Config(**{f.name: saved[f.name] for f in fields(Config) if f.init and f.name in saved})
    trial = manifest["trial"]
    model = FCNet(2, 3, cfg.n_hidden, cfg.width, fourier=cfg.fourier, sigma=cfg.sigma, domain=cfg.domain)
    model.load_state_dict(torch.load(run / "ckpt" / f"{trial}.pt", map_location="cpu", weights_only=True))

    out = Path(args.out) if args.out else run / "pic"
    out.mkdir(parents=True, exist_ok=True)
    draw_all(model, cfg, trial, run / "logs", out)
    if cfg.Re in ERTURK_COLUMNS:
        (_, _, eu), (_, _, ev) = erturk_errors(model, cfg.Re)
        print(f"Erturk rel_L2  u {eu:.4e}  v {ev:.4e}")
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
