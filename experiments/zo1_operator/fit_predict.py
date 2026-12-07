"""Fit the Zo-1 operator ladder (A1/A2/A3) over the pre-registered grid and predict val + test.

For each version (filtered, all):
  * loads data/inputs_<v>.npz (built by build_inputs.py from the repo's effect caches);
  * A1: level A1 (d=1, W=0)                                -> one prediction set
  * A2: level A2 at mu in {0.01, 0.1, 1}                   -> three prediction sets
  * A3: level A3 at mu x lam x r (3x3x4 = 36 configurations) -> prediction sets
Every fit uses ONLY the HepG2 training perturbations with donor support (X_fit, Y_fit); queries
(val/test) enter through their donor analogues only, and donor-less queries fall back to mean(Y)
(there are none in val/test for this benchmark - reported either way).

Outputs (per version):
  predictions/<v>/val/<name>.parquet    perturbation x gene deltas for the 60 val perturbations
  predictions/<v>/test/<name>.parquet   ... for the 312 test perturbations
  predictions/<v>/params/<name>.json    xb/yb/W/d summary + hyperparameters + counts
Names: zo1_A1 | zo1_A2_mu<p> | zo1_A3_mu<p>_lam<l>_r<r>  (dots in numbers become 'p').

Usage: python fit_predict.py [--version filtered|all]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from zo1op import LAM_DEFAULT, MU_DEFAULT, RANK_DEFAULT, fit, predict  # noqa: E402

MUS = [0.01, 0.1, 1.0]
LAMS = [1.0, 10.0, 100.0]
RANKS = [32, 64, 128, 256]


def tag(x) -> str:
    return f"{x:g}".replace(".", "p")


def config_names():
    """All ladder/grid configurations as (name, level, mu, lam, rank)."""
    out = [("zo1_A1", "A1", None, None, None)]
    out += [(f"zo1_A2_mu{tag(mu)}", "A2", mu, None, None) for mu in MUS]
    out += [
        (f"zo1_A3_mu{tag(mu)}_lam{tag(lam)}_r{r}", "A3", mu, lam, r)
        for mu in MUS
        for lam in LAMS
        for r in RANKS
    ]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None, choices=["filtered", "all"])
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    args = ap.parse_args()
    data = pathlib.Path(args.data_dir)
    for version in ([args.version] if args.version else ["filtered", "all"]):
        z = np.load(data / f"inputs_{version}.npz", allow_pickle=False)
        X_fit, Y_fit = z["X_fit"], z["Y_fit"]
        genes = [str(g) for g in z["genes"]]
        splits = {
            "val": (z["X_val"], z["have_val"], [str(p) for p in z["val_perts"]]),
            "test": (z["X_test"], z["have_test"], [str(p) for p in z["test_perts"]]),
        }
        for which, (Xq, have, perts) in splits.items():
            (HERE / "predictions" / version / which).mkdir(parents=True, exist_ok=True)
        (HERE / "predictions" / version / "params").mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        for name, level, mu, lam, rank in config_names():
            kw = {} if level == "A1" else {"mu": mu}
            if level == "A2":
                kw = {"mu": mu}
            if level == "A3":
                kw = {"mu": mu, "lam": lam, "rank": rank}
            p = fit(X_fit, Y_fit, level=level, **kw)
            preds = {}
            for which, (Xq, have, perts) in splits.items():
                out = predict(p, Xq, have=have)
                df = pd.DataFrame(out, index=perts, columns=genes)
                df.to_parquet(HERE / "predictions" / version / which / f"{name}.parquet")
                preds[which] = df
            meta = {
                "name": name, "level": level, "mu": mu, "lam": lam, "rank": rank,
                "n_fit": p["n_fit"], "n_genes": int(p["n_genes"]),
                "n_donor_less_val": int((~splits["val"][1]).sum()),
                "n_donor_less_test": int((~splits["test"][1]).sum()),
                "yb_norm": float(np.linalg.norm(p["yb"])),
                "d_min_max": [float(p["d"].min()), float(p["d"].max())],
                "W_frobenius": float(np.linalg.norm(p["W"])) if level == "A3" else 0.0,
                "secs": round(time.time() - t0, 1),
            }
            (HERE / "predictions" / version / "params" / f"{name}.json").write_text(json.dumps(meta, indent=1))
            print(f"[{version}] {name}: fit {meta['n_fit']} perts, "
                  f"W_fro={meta['W_frobenius']:.1f}, {meta['secs']}s cumulative", flush=True)

        # sanity: paper defaults are inside the grid; A2 default == stage-1 of A3 default
        assert (HERE / "predictions" / version / "test" / f"zo1_A3_mu{tag(MU_DEFAULT)}_lam{tag(LAM_DEFAULT)}_r{RANK_DEFAULT}.parquet").exists()
    print("done")


if __name__ == "__main__":
    main()
