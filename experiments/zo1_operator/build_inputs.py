"""Build the Zo-1 operator's fitting/query matrices from the benchmark repo's own caches.

Inputs (all fetched read-only from the server's prepared eval dir into ``data/``):
  data/baselines_<v>/effects_{k562,rpe1,jurkat,hepg2}.parquet   per-context effect matrices
      (baselines.py: mean log1p(CP10k) perturbed - control over the 2,000 model genes, cells with
       >= baselines.min_cells=20 per perturbation, TRAIN file only, knockdown-filtered per <v>)
  data/baselines_<v>/delta_transfer.parquet                     the transfer baseline's predictions
      for the 372 held-out perturbations (gate input)
  data/truth_<v>_test/delta_true.parquet                        gene space / order (gate input)
  experiments/perturbation_direction/data/splits/replogle_val60.json   val (60) / test (312) split

Outputs:
  data/inputs_<v>.npz        X_fit, Y_fit (HepG2 train perts with >= 1 donor), X_val, X_test,
                             have/ndon masks, perturbation lists, genes
  data/inputs_<v>.manifest.json   counts, gates (with numbers), input sha256, environment, git

Definitions (spec + repo):
  x(p) = uniform mean of delta(c', p) over the donor contexts c' in {k562, rpe1, jurkat} where p
         was measured (after the knockdown filter)  -- identical to the repo's `transfer` baseline
         (nan-skipping mean over stacked reindexed effect frames), gated against the saved file.
  Y(p) = delta(hepg2, p) from effects_hepg2 (train-file cells only).
  Fit set = effects_hepg2 index minus val/test perturbations (leakage guard, mirrors the kNN
         baseline's guard) minus perts without donor support.

Usage: python build_inputs.py [--version filtered|all] [--data-dir data]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

DONORS = ["k562", "rpe1", "jurkat"]
TARGET = "hepg2"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def build(version: str, data: pathlib.Path) -> dict:
    split = json.loads((ROOT / "experiments/perturbation_direction/data/splits/replogle_val60.json").read_text())
    val_perts, test_perts = list(split["val"]), list(split["test"])
    assert len(val_perts) == 60 and len(test_perts) == 312 and not (set(val_perts) & set(test_perts))

    genes_frame = pd.read_parquet(data / f"truth_{version}_test/delta_true.parquet")
    genes = list(genes_frame.columns)
    genes_full = pd.read_parquet(data / f"truth_{version}/delta_true.parquet")
    assert list(genes_full.columns) == genes and set(genes_full.index) == set(val_perts) | set(test_perts)

    eff = {}
    for ctx in DONORS + [TARGET]:
        df = pd.read_parquet(data / f"baselines_{version}/effects_{ctx}.parquet")
        assert list(df.columns) == genes, f"effects_{ctx}: gene order/set differs from truth"
        assert not df.isna().any().any(), f"effects_{ctx}: unexpected NaN"
        eff[ctx] = df

    # --- leakage guard: no HepG2 val/test response may enter the fitting set -------------------
    hepg2 = eff[TARGET]
    held = set(val_perts) | set(test_perts)
    leaked = sorted(set(hepg2.index) & held)
    fit_candidates = [p for p in hepg2.index if p not in held]  # keep cache order

    # --- donor analogues x(p) over the union of queried perturbations --------------------------
    queries = fit_candidates + val_perts + test_perts
    stack = np.stack([eff[ctx].reindex(index=queries).to_numpy() for ctx in DONORS], axis=-1)  # (n_q, G, 3), NaN = unmeasured
    import warnings

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN mean, masked below
        X_all = np.nanmean(stack, axis=-1)  # uniform mean over measured donors
    have_all = ~np.isnan(X_all).any(axis=1)
    ndon_all = (~np.isnan(stack)).sum(axis=-1)
    X_all = np.where(have_all[:, None], X_all, 0.0)  # placeholder rows; masked by `have` everywhere

    pos = {p: i for i, p in enumerate(queries)}
    fit_idx = [pos[p] for p in fit_candidates if have_all[pos[p]]]
    fit_no_donor = [p for p in fit_candidates if not have_all[pos[p]]]
    X_fit, Y_fit = X_all[fit_idx], hepg2.loc[[queries[i] for i in fit_idx]].to_numpy()
    assert not np.isnan(Y_fit).any()

    val_idx = np.array([pos[p] for p in val_perts])
    test_idx = np.array([pos[p] for p in test_perts])

    # --- GATE: reconstructed x(test) == saved transfer baseline --------------------------------
    saved_transfer = pd.read_parquet(data / f"baselines_{version}/delta_transfer.parquet")
    assert list(saved_transfer.columns) == genes
    rows = [p for p in test_perts if p in saved_transfer.index]
    mine = X_all[test_idx][[list(test_perts).index(p) for p in rows]]
    theirs = saved_transfer.loc[rows].to_numpy()
    finite = np.isfinite(theirs)
    max_abs_diff = float(np.abs(mine[finite] - theirs[finite]).max()) if finite.any() else float("nan")
    n_rows_all_nan_saved = int(np.isnan(saved_transfer.to_numpy()).all(axis=1).sum())
    gate_transfer = {
        "rows_compared": int(finite.sum()),
        "max_abs_diff": max_abs_diff,
        "saved_all_nan_rows": n_rows_all_nan_saved,
        "test_perts_missing_from_transfer_file": sorted(set(test_perts) - set(saved_transfer.index)),
        "pass": bool(max_abs_diff < 1e-9),
    }
    assert gate_transfer["pass"], f"transfer gate failed: {gate_transfer}"

    # --- cross-check against the kNN baseline's own fitting count (same >=1-donor criterion) ----
    info = json.loads((data / f"baselines_{version}/baselines_info.json").read_text())
    knn_n_train = info.get("learned_baselines", {}).get("knn", {}).get("n_train")
    gate_knn_count = {"knn_n_train": knn_n_train, "my_fit_set": len(fit_idx),
                      "pass": knn_n_train in (None, len(fit_idx))}

    out = {
        "X_fit": X_fit, "Y_fit": Y_fit,
        "fit_perts": np.array([queries[i] for i in fit_idx]),
        "val_perts": np.array(val_perts), "test_perts": np.array(test_perts),
        "X_val": X_all[val_idx], "X_test": X_all[test_idx],
        "have_val": have_all[val_idx], "have_test": have_all[test_idx],
        "ndon_val": ndon_all[val_idx], "ndon_test": ndon_all[test_idx],
        "ndon_fit": ndon_all[fit_idx],
        "genes": np.array(genes),
    }
    np.savez(data / f"inputs_{version}.npz", **out)

    manifest = {
        "version": version,
        "counts": {
            "hepg2_train_perts_in_cache": len(hepg2),
            "leaked_held_out_perts_excluded": leaked,
            "fit_candidates": len(fit_candidates),
            "fit_set_with_donor_support": len(fit_idx),
            "fit_candidates_without_donor_support": fit_no_donor,
            "val_perts": len(val_perts), "val_perts_without_donor": int((~have_all[val_idx]).sum()),
            "val_perts_without_donor_list": [val_perts[i] for i in np.flatnonzero(~have_all[val_idx])],
            "test_perts": len(test_perts), "test_perts_without_donor": int((~have_all[test_idx]).sum()),
            "test_perts_without_donor_list": [test_perts[i] for i in np.flatnonzero(~have_all[test_idx])],
            "donors_per_test_pert_mean": float(ndon_all[test_idx].mean()),
            "donors_per_fit_pert_mean": float(ndon_all[fit_idx].mean()),
        },
        "gates": {"transfer_identity": gate_transfer, "knn_fit_count": gate_knn_count},
        "inputs_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                data / f"baselines_{version}/effects_{c}.parquet" for c in DONORS + [TARGET]
            ] + [
                data / f"baselines_{version}/delta_transfer.parquet",
                data / f"baselines_{version}/baselines_info.json",
                data / f"truth_{version}_test/delta_true.parquet",
                ROOT / "experiments/perturbation_direction/data/splits/replogle_val60.json",
            ]
        },
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
        },
        "git": {"repo": str(ROOT), "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))},
    }
    (data / f"inputs_{version}.manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None, choices=["filtered", "all"], help="default: both")
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    args = ap.parse_args()
    data = pathlib.Path(args.data_dir)
    versions = [args.version] if args.version else ["filtered", "all"]
    for v in versions:
        m = build(v, data)
        c = m["counts"]
        print(f"[{v}] fit_set={c['fit_set_with_donor_support']} (of {c['fit_candidates']} HepG2 train perts; "
              f"{len(c['fit_candidates_without_donor_support'])} without donors excluded)  "
              f"val_wo_donors={c['val_perts_without_donor']}  test_wo_donors={c['test_perts_without_donor']}  "
              f"transfer-gate maxdiff={m['gates']['transfer_identity']['max_abs_diff']:.2e}  "
              f"knn-count-gate={'PASS' if m['gates']['knn_fit_count']['pass'] else 'CHECK'}")


if __name__ == "__main__":
    main()
