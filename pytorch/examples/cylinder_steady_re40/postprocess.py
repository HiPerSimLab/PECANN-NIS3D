"""Draw every figure of a trial from its checkpoint and logs, without training (finished or still running),
and print the Table 2 quantities.

    python postprocess.py runs/re40_mdot_dpdn_mlp_t1              # into the run's pic/
    python postprocess.py runs/re40_mdot_dpdn_mlp_t1 --out tmp/   # somewhere else
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch

from config import Config
from diagnostics import draw_all, table2
from nis3d.networks import FCNet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="a run folder, e.g. runs/re40_mdot_dpdn_mlp_t1")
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
    cd, cl, ts, lw = table2(model, cfg)
    print(f"C_D {cd:.4f}  C_L {cl:.2e}  theta_s {ts:.2f} deg  L_w/D {lw:.3f}")
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
