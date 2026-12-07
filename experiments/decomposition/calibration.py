"""Calibration-size curve: how many HepG2 training perturbations until kNN / the operator recover gamma?

Question (task spec step 3): for nested random subsets of the HepG2 TRAINING perturbations that have
donor support (the operator/kNN fitting pool, n_pool = 906 filtered), how do the three report scores
and the two diagnostic alignments of

  * kNN          (repo transfer_models.knn_transfer, reference library restricted to the subset,
                  k re-chosen by its internal 5-fold CV on the subset, ks adapted to n >= 2k)
  * op_A2        (Zo-1 stage 1 only, mu = 0.1)
  * op_A3        (full Zo-1 operator, mu = 0.1, lam = 10, r = min(128, n-1); paper defaults otherwise)
  * ridge        (plain multivariate ridge donor-mean -> HepG2 response, lam = 10, no diagonal stage,
                  no truncation -- control)
  * transfer@n=0 (the plain donor analogue x(p) itself; reported from the frozen transfer baseline,
                  "no intercept"; the fitted methods are undefined at n = 0)

vary with n in {10, 25, 50, 100, 150, 300} (5 nested subsets each, seeds 0-4: prefix of the seeded
permutation of the pool) and at n = all? At n = all the validation-selected operator configuration
(from ../zo1_operator/selection/selection_<v>.json) is additionally reported. Per the pre-registration
of this experiment: hyperparameters are NOT retuned per n beyond r = min(128, n-1); selection used the
validation perturbations only.

Scores come from the repo's own evaluate.py (canonical flags, chunked <= 10 baselines per call because
of its plot palette cap), so the three scores are computed exactly as in the frozen tables -- on the
312 test perturbations with evaluate.py's own >= 5-DEG panel (NOT the 191 shared panel; horizontal
reference lines are rescored in the same convention from the same code path, so lines and curves are
comparable). Diagnostics per run: perturbed-reference Pearson corr(delta_hat - T_train, delta - T_train)
over all 312 test perturbations, and corr(eps_hat, gamma-) over Q = balanced-set ∩ test (gamma- needs
the balanced tensor; T_train fixed to the full-training centroid for comparability across n).

Leakage: every fit sees only (a) donor-cache rows of the subset perturbations and (b) their HepG2
TRAIN responses (Y from effects_hepg2, train file only). Test perturbations enter only through their
donor analogues. The ground-truth tensors are used exclusively for post-hoc correlation diagnostics,
never inside any fitting function (structural: fits here take X/Y arrays derived from caches only).

Gates: knn at n=all must reproduce the frozen delta_knn.parquet; op_A2/op_A3 at n=all must reproduce
the task-1 finals (zo1_A2_default / zo1_A3_default parquets) -- identical inputs and code paths.

Usage: python calibration.py [--version filtered]   (curves run on the filtered primary version)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "zo1_operator"))

from experiments.perturbation_direction.baselines.transfer_models import knn_transfer  # noqa: E402
from attribution import corr_rows  # noqa: E402  (selftested vectorised gene-wise Pearson)
from zo1op import _solve_W, fit as zo1_fit, predict as zo1_predict  # noqa: E402

ZO1 = HERE.parent / "zo1_operator"
PY = "/home/david/anaconda3/envs/scldm/bin/python"
EVALUATE = ROOT / "experiments/perturbation_direction/evaluation/evaluate.py"
SIZES = [10, 25, 50, 100, 150, 300]
SEEDS = [0, 1, 2, 3, 4]
COMMON = ["--exclude-target", "--min-degs", "5", "--eps", "0.0", "--seed", "0",
          "--unchanged-max-effect", "0.05", "--unchanged-min-padj", "0.5", "--min-unchanged", "20"]


# ----------------------------------------------------------------------------- data
def load_context(version: str) -> dict:
    z = np.load(ZO1 / "data" / f"inputs_{version}.npz")
    split = json.loads((ROOT / "experiments/perturbation_direction/data/splits/replogle_val60.json").read_text())
    eff = {c: pd.read_parquet(ZO1 / "data" / f"baselines_{version}/effects_{c}.parquet")
           for c in ("k562", "rpe1", "jurkat", "hepg2")}
    truth = pd.read_parquet(ZO1 / "data" / f"truth_{version}/delta_true.parquet")
    genes = [str(g) for g in z["genes"]]
    assert list(truth.columns) == genes
    t = np.load(HERE / f"tensor_{version}.npz", allow_pickle=False)
    P = [str(p) for p in t["P"]]
    Q = sorted(set(P) & set(split["test"]))
    idx_Q = {p: i for i, p in enumerate(P)}
    gm = t["gamma_minus"].astype(np.float64)
    T_train = eff["hepg2"].mean(axis=0).reindex(genes).to_numpy()
    return {
        "version": version, "genes": genes, "pool": [str(p) for p in z["fit_perts"]],
        "X_fit": z["X_fit"], "Y_fit": z["Y_fit"], "X_test": z["X_test"], "have_test": z["have_test"],
        "test_perts": [str(p) for p in z["test_perts"]], "eff": eff, "truth": truth,
        "Q": Q, "gamma_minus_Q": gm[[idx_Q[p] for p in Q]], "T_train": T_train,
        "t_norm2": float(T_train @ T_train),
    }


# ----------------------------------------------------------------------------- predictors
def subset_indices(ctx: dict, n: int, seed: int) -> np.ndarray:
    """Nested subset: prefix of the seeded permutation of the fitting pool."""
    perm = np.random.default_rng(seed).permutation(len(ctx["pool"]))
    return np.sort(perm[:n]) if n < len(ctx["pool"]) else np.arange(len(ctx["pool"]))


def pred_from_xy(ctx: dict, Xy: np.ndarray, Yy: np.ndarray, level: str, **kw) -> pd.DataFrame:
    p = zo1_fit(Xy, Yy, level=level, **kw)
    out = zo1_predict(p, ctx["X_test"], have=ctx["have_test"])
    return pd.DataFrame(out, index=ctx["test_perts"], columns=ctx["genes"])


def run_method(ctx: dict, method: str, n: int, seed: int | None, sel_params: dict | None = None):
    """One (method, n, seed) prediction of the 312 test deltas. Returns (df, info)."""
    pos = {p: i for i, p in enumerate(ctx["pool"])}
    if method == "transfer":  # n = 0 only: the plain donor analogue, no intercept
        out = np.where(ctx["have_test"][:, None], ctx["X_test"], np.nan)
        df = pd.DataFrame(out, index=ctx["test_perts"], columns=ctx["genes"]).dropna(how="all")
        return df, {"note": "plain transfer, no intercept"}
    idx = subset_indices(ctx, n, seed if seed is not None else 0)
    sub_perts = [ctx["pool"][i] for i in idx]
    Xs, Ys = ctx["X_fit"][idx], ctx["Y_fit"][idx]
    nn = len(idx)
    if method == "knn":
        others = ["k562", "rpe1", "jurkat"]
        ks = tuple(k for k in (5, 10, 20, 50) if nn >= 2 * k)
        df, info = knn_transfer(ctx["eff"], "hepg2", others, sub_perts, ctx["test_perts"], ctx["genes"], ks=ks)
        return df, info
    if method == "op_a2":
        return pred_from_xy(ctx, Xs, Ys, "A2", mu=0.1), {"mu": 0.1}
    if method == "op_a3":
        prm = sel_params or {"mu": 0.1, "lam": 10.0, "rank": min(128, nn - 1)}
        return pred_from_xy(ctx, Xs, Ys, "A3", mu=prm["mu"], lam=prm["lam"], rank=min(prm["rank"], nn - 1)), prm
    if method == "ridge":
        xb, yb = Xs.mean(0), Ys.mean(0)
        W = _solve_W(Xs - xb, Ys - yb, 10.0, dual=None)
        out = yb + (ctx["X_test"] - xb) @ W
        out[~ctx["have_test"]] = yb
        return pd.DataFrame(out, index=ctx["test_perts"], columns=ctx["genes"]), {"lam": 10.0}
    raise ValueError(method)


# ----------------------------------------------------------------------------- scoring via evaluate.py
def score_chunks(runs: dict[str, pathlib.Path], ctx: dict, out_root: pathlib.Path) -> dict[str, dict]:
    """Chunked canonical evaluate.py runs; returns {run_name: {full/specific/unchanged medians}}."""
    items = sorted(runs.items())
    scores: dict[str, dict] = {}
    n_chunks = (len(items) + 9) // 10
    for ci in range(n_chunks):
        chunk = dict(items[ci * 10:(ci + 1) * 10])
        out_dir = out_root / f"chunk{ci}"
        cmd = [PY, str(EVALUATE), "--truth-dir", str(ZO1 / "data" / f"truth_{ctx['version']}_test"),
               "--baseline"] + [f"{name}={path}" for name, path in chunk.items()]
        cmd += ["--specific-ref", str(ZO1 / "data" / f"baselines_{ctx['version']}/delta_generic.parquet")]
        cmd += COMMON + ["--out-dir", str(out_dir)]
        marker = out_root / f".done_chunk{ci}"
        if marker.exists():
            pass
        else:
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"evaluate chunk {ci} failed:\n{proc.stderr[-2000:]}")
            marker.write_text(f"secs={time.time()-t0:.0f}\n")
            print(f"[score] chunk {ci}/{n_chunks - 1} done ({time.time()-t0:.0f}s)", flush=True)
        for suffix, key in (("", "full"), ("_specific", "specific"), ("_unchanged", "unchanged")):
            s = out_dir / f"summary{suffix}.csv"
            if not s.exists():
                continue
            summ = pd.read_csv(s, index_col=0)
            col = "balanced_acc_median" if key != "unchanged" else "detect_auroc_median"
            for name in chunk:
                if name in summ.index:
                    scores.setdefault(name, {})[key] = float(summ.loc[name, col])
    return scores


# ----------------------------------------------------------------------------- vector diagnostics
def diagnostics(ctx: dict, df: pd.DataFrame) -> dict:
    T = ctx["T_train"]
    test = df.reindex(index=ctx["test_perts"])
    ok = test.notna().all(1).to_numpy()
    Dh = test.to_numpy()[ok]
    Dt = ctx["truth"].loc[ctx["test_perts"]].to_numpy()
    ok_t = np.isfinite(Dt).all(1)
    pref = corr_rows(Dh[ok & ok_t] - T, Dt[ok & ok_t] - T)
    tau_hat = (Dh @ T) / ctx["t_norm2"]
    eps_hat = Dh - np.outer(tau_hat, T)
    q_mask = np.array([p in set(ctx["Q"]) for p in np.asarray(ctx["test_perts"])[ok]])
    Gm = ctx["gamma_minus_Q"]
    q_index = {p: i for i, p in enumerate(ctx["Q"])}
    rows = [q_index[p] for p, m in zip(np.asarray(ctx["test_perts"])[ok], q_mask) if m]
    gmr = corr_rows(eps_hat[q_mask], Gm[rows]) if rows else np.array([])
    return {"pref_median_312": float(np.nanmedian(pref)) if pref.size else np.nan,
            "gmr_median_Q": float(np.nanmedian(gmr)) if gmr.size else np.nan,
            "n_pref": int(np.isfinite(pref).sum()), "n_gmr": int(np.isfinite(gmr).sum())}


# ----------------------------------------------------------------------------- main
def main(version: str = "filtered"):
    ctx = load_context(version)
    n_pool = len(ctx["pool"])
    print(f"[{version}] pool = {n_pool} HepG2 train perts with donor support; Q = {len(ctx['Q'])}; sizes {SIZES} + all")
    preds_dir = HERE / "calibration_preds" / version
    eval_root = HERE / f"eval_calib_{version}"
    preds_dir.mkdir(parents=True, exist_ok=True)

    sel_path = ZO1 / "selection" / f"selection_{version}.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else None
    sel_prm = ({"mu": sel["chosen"]["mu"], "lam": sel["chosen"]["lam"], "rank": sel["chosen"]["rank"]}
               if sel else None)

    runs: dict[str, pathlib.Path] = {}
    rows = []
    t0 = time.time()

    def emit(method: str, n: int, seed, df: pd.DataFrame, info: dict):
        name = f"{method}_n{n}" + (f"_s{seed}" if isinstance(seed, int) and method != "transfer" else "")
        path = preds_dir / f"{name}.parquet"
        df.to_parquet(path)
        runs[name] = path
        rec = {"version": version, "method": method, "n": n, "seed": seed if seed is not None else "",
               "run": name, **{k: v for k, v in info.items() if isinstance(v, (int, float, str))},
               **diagnostics(ctx, df)}
        rows.append(rec)
        print(f"  [{name}] pref={rec['pref_median_312']:.3f} gmr={rec['gmr_median_Q']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    def emit_ref(run_name: str, df: pd.DataFrame, note: str):
        """Reference prediction (frozen/half-B) recorded with its same-convention diagnostics."""
        rows.append({"version": version, "method": run_name, "n": -1, "seed": "", "run": run_name,
                     "note": note, **diagnostics(ctx, df)})

    # n = 0: plain transfer (no intercept)
    emit("transfer", 0, None, run_method(ctx, "transfer", 0, None)[0], {})
    # references rescored in the same convention (horizontal lines of the figure); their vector
    # diagnostics go through the same emit() bookkeeping so they land in the curve table
    bl = ZO1 / "data" / f"baselines_{version}"
    sc = pd.read_parquet(HERE / "data/sclDM_pred_seed0.parquet")
    ctrl = sc[sc.index.astype(str) == "non-targeting"].iloc[0]
    sc_eff = sc.drop(index=sc.index[sc.index.astype(str) == "non-targeting"]).sub(ctrl, axis=1)
    sc_eff.to_parquet(preds_dir / "ref_scLDM_s0.parquet")
    runs["ref_scLDM_s0"] = preds_dir / "ref_scLDM_s0.parquet"
    for nm, src in [("ref_knn_frozen", bl / "delta_knn.parquet"), ("ref_transfer", bl / "delta_transfer.parquet"),
                    ("ref_ceiling_halfB", ZO1 / "data" / f"truth_{version}/delta_half_b.parquet")]:
        d = pd.read_parquet(src).reindex(index=ctx["test_perts"], columns=ctx["genes"])
        d.to_parquet(preds_dir / f"{nm}.parquet")
        runs[nm] = preds_dir / f"{nm}.parquet"
    ref_notes = {"ref_scLDM_s0": "frozen scLDM seed-0 predictions (w2_ema), same-convention rescore",
                 "ref_knn_frozen": "frozen kNN baseline predictions (library = all 906)",
                 "ref_transfer": "plain transfer baseline, no intercept (= the n=0 row)",
                 "ref_ceiling_halfB": "GT-derived: half-B effects rescored as an ordinary baseline -- LABEL-"
                                      "OVERLAPPING (its cells are in the truth DEGs, full~=1.0); NOT the frozen "
                                      "split-half ceiling (which scores against independent half-A labels); kept "
                                      "for the gamma-alignment diagnostics only, excluded from the figure"}
    for nm, path in runs.items():
        if nm.startswith("ref_"):
            emit_ref(nm, pd.read_parquet(path), ref_notes[nm])

    # the curve
    for n in SIZES:
        for seed in SEEDS:
            for method in ("knn", "op_a2", "op_a3", "ridge"):
                df, info = run_method(ctx, method, n, seed)
                emit(method, n, seed, df, info)
    # n = all (+ validation-selected operator config reported separately; defaults stay canonical)
    for method in ("knn", "op_a2", "op_a3", "ridge"):
        prm_default = {"mu": 0.1, "lam": 10.0, "rank": min(128, n_pool - 1)}
        df, info = run_method(ctx, method, n_pool, None,
                              prm_default if method == "op_a3" else None)
        emit(method, n_pool, None, df, info)
    if sel_prm:
        df, info = run_method(ctx, "op_a3", n_pool, None, sel_prm)
        emit("op_a3_sel", n_pool, None, df, {**info, "selected_on": "validation only (pre-registered rule)"})

    # gates against frozen / task-1 predictions
    gates = {}
    mine = pd.read_parquet(preds_dir / f"knn_n{n_pool}.parquet")
    frozen = pd.read_parquet(bl / "delta_knn.parquet").reindex(index=mine.index, columns=ctx["genes"])
    gates["knn_vs_frozen_max_abs_diff"] = float(np.abs(mine.to_numpy() - frozen.to_numpy()).max())
    for meth, fin_name in (("op_a2", "zo1_A2_default"), ("op_a3", "zo1_A3_default")):
        t1 = pd.read_parquet(ZO1 / "predictions" / version / "final" / f"{fin_name}.parquet")
        a = pd.read_parquet(preds_dir / f"{meth}_n{n_pool}.parquet")
        gates[f"{meth}_vs_task1_max_abs_diff"] = float(
            np.abs(a.reindex(index=t1.index, columns=ctx["genes"]).to_numpy() - t1.to_numpy()).max())
    gates["pass"] = bool(gates["knn_vs_frozen_max_abs_diff"] < 1e-9
                         and all(v < 1e-12 for k, v in gates.items() if k.endswith("task1_max_abs_diff")))
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / f"calibration_gates_{version}.json").write_text(json.dumps(gates, indent=1))
    print(f"[gates] {gates}")
    if not gates["pass"]:
        raise SystemExit("calibration gates FAILED -- see calibration_gates json; refusing to tabulate")

    # score everything through evaluate.py
    scores = score_chunks(runs, ctx, eval_root)
    for r in rows:
        r.update(scores.get(r["run"], {}))
    curve = pd.DataFrame(rows)
    curve.to_csv(HERE / "tables" / f"calibration_curve_{version}.csv", index=False)

    # aggregate over seeds + saturation markers (curve methods only -- refs are single-point lines)
    curve_methods = ["knn", "op_a2", "op_a3", "ridge"]
    agg = (curve[curve.method.isin(curve_methods)].groupby(["method", "n"])
           [["pref_median_312", "gmr_median_Q", "full", "specific", "unchanged"]]
           .agg(["mean", "min", "max"]).round(4))
    agg.to_csv(HERE / "tables" / f"calibration_summary_{version}.csv")
    sat = saturation(curve)
    sat.to_csv(HERE / "tables" / f"calibration_saturation_{version}.csv", index=False)
    print(sat.to_string(index=False))
    make_figure(curve, version)
    print(f"total {time.time()-t0:.0f}s; wrote tables/calibration_*_{version}.csv and figures/calibration_curve_{version}.png")


def saturation(curve: pd.DataFrame) -> pd.DataFrame:
    """First n whose seed-mean reaches >= 95% of the n=all value (per method x metric); n/a near zero.

    Only meaningful for metrics bounded away from zero (the three scores, pref): for gamma-alignments
    sitting near/below zero the '95% of all' target is itself meaningless -- rows are marked n/a there.
    """
    out = []
    methods = ["knn", "op_a2", "op_a3", "ridge"]
    metrics = ["full", "specific", "unchanged", "pref_median_312", "gmr_median_Q"]
    for m in methods:
        sub = curve[(curve.method == m) & (curve.n != curve.n.max())].groupby("n")[metrics].mean()
        allv = curve[(curve.method == m) & (curve.n == curve.n.max())][metrics].mean()
        for met in metrics:
            v_all = allv[met]
            row = {"method": m, "metric": met, "value_at_n_all": float(v_all) if np.isfinite(v_all) else np.nan}
            ok = np.isfinite(v_all) and abs(v_all) > 0.05 and not (met == "gmr_median_Q" and v_all < 0.15)
            first = np.nan
            if ok:
                hit = sub[met] >= 0.95 * v_all if v_all > 0 else sub[met] <= 0.95 * v_all
                hit = hit.dropna()
                first = float(hit.index[hit.argmax()]) if hit.any() else np.nan
            row["n_95pct_of_all"] = first
            row["note"] = "" if ok else "near-zero / negative gamma alignment: 95%-of-all not interpretable"
            out.append(row)
    return pd.DataFrame(out)


def make_figure(curve: pd.DataFrame, version: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.perturbation_direction.evaluation.evaluate import (  # noqa: E402
        SERIES, SURFACE, TEXT, TEXT_2, style_axes,
    )
    style = {"knn": "#4C78A8", "op_a2": "#54A24B", "op_a3": "#E45756", "op_a3_sel": "#B0413E",
             "ridge": "#9467BD", "ref_scLDM_s0": "#222222", "ref_ceiling_halfB": "#7F7F7F",
             "ref_transfer": "#9E9E9E"}
    panels = [("full", "full effect: median balanced sign accuracy"),
              ("specific", "knockdown-specific: median balanced sign accuracy"),
              ("unchanged", "detection: median AUROC (changed vs unchanged)"),
              ("pref_median_312", "perturbed-reference Pearson (all 312)"),
              ("gmr_median_Q", "corr(pred - template, gamma-HepG2^-) (Q set)")]
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.4), facecolor=SURFACE)
    xs = sorted(n for n in curve.n.unique() if n > 0)
    for ax, (met, ylabel) in zip(axes, panels):
        style_axes(ax)
        for m in ["knn", "op_a2", "op_a3", "op_a3_sel", "ridge"]:
            sub = curve[(curve.method == m) & (curve.n.isin(xs))]
            if sub.empty:
                continue
            g = sub.groupby("n")[met].agg(["mean", "min", "max"])
            color = style.get(m, None) or SERIES[0]
            ls = ":" if m == "op_a3_sel" else "-"
            ax.plot(g.index, g["mean"], ls, color=color, lw=2, marker="o", ms=5, label=m, mec=SURFACE, mew=1)
            if g["min"].notna().any():
                ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.15, lw=0)
        for ref, lab in (("ref_scLDM_s0", "scLDM_s0 (frozen preds)"),
                         ("ref_transfer", "transfer (n=0)")):
            r = curve[curve.run == ref]
            if len(r) and np.isfinite(r[met].iloc[0]):
                ax.axhline(r[met].iloc[0], color="#555555", lw=1.2, ls="--" if ref != "ref_transfer" else ":",
                           label=lab)
        # no ceiling line: rescoring the half-B GT vector as an ordinary baseline is label-overlapping
        # (its cells are part of the truth DEGs -> full ~= 1.0); the frozen split-half ceiling lives in
        # ../zo1_operator/results/tables (shared-panel convention) and is quoted in RESULTS.md instead.
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel("HepG2 calibration perturbations (nested subsets, seeds 0-4; log scale)", color=TEXT_2, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
        ax.set_title(met if met in ("full", "specific", "unchanged") else ylabel.split(" (")[0],
                     color=TEXT, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT_2, loc="best")
    fig.suptitle(f"How many HepG2 training perturbations to recover the interaction? ({version}; scores on "
                 f"evaluate.py's own >=5-DEG panel of the 312 test perturbations)", color=TEXT, fontsize=12, x=0.01,
                 ha="left")
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figdir / f"calibration_curve_{version}.png", dpi=160)
    fig.savefig(figdir / f"calibration_curve_{version}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="filtered")
    args = ap.parse_args()
    main(args.version)
