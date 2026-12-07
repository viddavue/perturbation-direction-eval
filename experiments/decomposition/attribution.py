"""Post-hoc attribution of every method's predicted effects to the AITHYRA-style components.

Ground-truth components come from tensor.py's balanced-tensor decomposition (mu/alpha/beta/gamma)
and its leave-target-out variants (T, beta_minus, gamma_minus). They are DIAGNOSTICS ONLY: nothing
here fits anything, and no predictor ever sees them (structural guarantee: this module contains no
fitting code path; calibration.py's fitting functions take cache-derived X/Y exclusively -- see
NOTES.md leakage audit).

Notation: tau = this project's shared-response/template coefficient; beta/gamma keep the AITHYRA
meanings (conserved perturbation effect / line x perturbation interaction).

For every method and every test perturbation p in Q = P(intersection) cap test (the balanced-set
perturbations among the 312 held-out ones), on the shared 2,000-gene space:

  a. perturbed-reference Pearson   pref   = corr(delta_hat - T_train, delta - T_train)
     (T_train = centroid of the HepG2 TRAINING responses, fixed for all methods)
  b. template decomposition        tau    = <delta, T_train>/||T_train||^2,  tau_hat likewise;
     eps = delta - tau*T_train, eps_hat = delta_hat - tau_hat*T_train;
     per-pert gene-wise corr(eps_hat, eps); across-pert corr(tau, tau_hat);
     fraction of predicted second moment in the template direction (tau_hat^2 ||T||^2 / ||delta_hat||^2)
  c. component alignments          corr(delta_hat, beta_p), corr(delta_hat, gamma_hepg2,p),
     corr(delta_hat, beta-_p), corr(delta_hat, gamma-_p), and the *_resid versions after projecting
     T_train out of delta_hat (note: that projection yields exactly eps_hat, so *_resid == corr(eps_hat, .));
  paired statistics vs scLDM_s0 and kNN on the per-perturbation quantities (repo stats.py:
  bootstrap CI + two-sided Wilcoxon + Holm within each (version, quantity) family);
  DEG-binned gamma-_alignment figure for scLDM_s0 / kNN / operator A3.

Circularity flags (marked in the tables, not interpreted): `transfer` is built from the same donor
responses that define beta-/gamma-; `generic` is one constant vector (degenerate alignments);
`ceiling_halfB` is ground-truth-derived; mlp/prior output direction confidences, not effect sizes.

Usage: python attribution.py [--version filtered|all]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "zo1_operator"))

from experiments.perturbation_direction.evaluation import stats as repo_stats  # noqa: E402

ZO1 = HERE.parent / "zo1_operator"
DONORS = ["k562", "rpe1", "jurkat"]
TARGET = "hepg2"
QUANTITIES = ["pref", "epc", "cgmr", "cbr", "cbmr", "tvf_hat"]  # per-perturbation paired quantities
COMPARATORS = ["scLDM_s0", "knn"]
BIN_METHODS = ["scLDM_s0", "knn", "zo1_A3_selected"]


# ----------------------------------------------------------------------------- vectorised corr
def corr_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Gene-wise Pearson correlation between corresponding rows of A and B (NaN where undefined)."""
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    num = (Ac * Bc).sum(1)
    den = np.sqrt((Ac * Ac).sum(1) * (Bc * Bc).sum(1))
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out


def _selftest_corr():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((37, 60)), rng.standard_normal((37, 60)) * 3 + 2
    A[5] = 1.0  # constant row -> NaN
    got = corr_rows(A, B)
    for i in (0, 3, 20, 36):
        assert abs(got[i] - pearsonr(A[i], B[i]).statistic) < 1e-10
    assert np.isnan(got[5])
    print("[selftest] corr_rows matches scipy.pearsonr")


# ----------------------------------------------------------------------------- inputs
def load_methods(version: str) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """{method: delta_hat frame (pert x gene)} + {method: flag/note}."""
    preds: dict[str, pd.DataFrame] = {}
    flags: dict[str, str] = {}

    def add(name, path, *, control_row=None, note=""):
        df = pd.read_parquet(path)
        if control_row is not None and control_row in df.index.astype(str):
            ctrl = df[df.index.astype(str) == control_row].iloc[0]
            df = df.drop(index=df.index[df.index.astype(str) == control_row])
            df = df.sub(ctrl, axis=1)  # generated perturbed profile - generated control profile
        preds[name] = df.astype(np.float64)
        flags[name] = note

    for s in (0, 1, 2):
        add(f"scLDM_s{s}", HERE / f"data/sclDM_pred_seed{s}.parquet", control_row="non-targeting",
            note="generated effect (perturbed - control), frozen w2_ema generations, reused")
    bl = ZO1 / "data" / f"baselines_{version}"
    for name in ("knn", "transfer", "generic"):
        note = {"knn": "", "transfer": "CIRCULAR wrt beta-/gamma-: built from the same donor responses",
                "generic": "degenerate: one constant vector for all perturbations"}[name]
        add(name, bl / f"delta_{name}.parquet", note=note)
    for name in ("mlp", "prior"):
        add(name, HERE / f"data/delta_{name}_{version}.parquet",
            note="direction confidence P(up)-0.5-like, not an effect size")
    fin = ZO1 / "predictions" / version / "final"
    for name in ("zo1_A1", "zo1_A2_default", "zo1_A2_selected", "zo1_A3_default", "zo1_A3_selected"):
        add(name, fin / f"{name}.parquet", note="Zo-1 operator ladder (train-only fit)")
    add("ceiling_halfB", ZO1 / "data" / f"truth_{version}/delta_half_b.parquet",
        note="GT-derived diagnostic (split-half effect of half B)")
    return preds, flags


def main(version: str):
    _selftest_corr()
    split = json.loads((ROOT / "experiments/perturbation_direction/data/splits/replogle_val60.json").read_text())
    test_perts = list(split["test"])
    z = np.load(HERE / f"tensor_{version}.npz", allow_pickle=False)
    P = [str(p) for p in z["P"]]
    genes = [str(g) for g in z["genes"]]
    gamma_full = z["gamma"]                       # (4, |P|, G) float32, line order k562/rpe1/jurkat/hepg2
    gamma_hep = gamma_full[len(DONORS)]           # hepG2 slice (interaction of the target line)
    beta_p = z["beta"].astype(np.float64)         # (|P|, G)
    beta_minus = z["beta_minus"].astype(np.float64)
    gamma_minus = z["gamma_minus"].astype(np.float64)
    pos_P = {p: i for i, p in enumerate(P)}

    truth = pd.read_parquet(ZO1 / "data" / f"truth_{version}/delta_true.parquet")
    assert list(truth.columns) == genes
    eff_hep = pd.read_parquet(ZO1 / "data" / f"baselines_{version}/effects_hepg2.parquet")
    assert list(eff_hep.columns) == genes
    T_train = eff_hep.mean(axis=0).to_numpy()     # fixed reference centroid (train perts only)
    t_norm2 = float(T_train @ T_train)

    Q = sorted(set(P) & set(test_perts))
    print(f"[{version}] balanced set |P| = {len(P)}; Q = P ∩ test = {len(Q)} of {len(test_perts)} test perturbations")
    if len(Q) < 60:
        print(f"*** WARNING: only {len(Q)} test perturbations are in the balanced set (< 60): the beta/gamma\n"
              f"*** attribution covers those {len(Q)}; the template-based quantities (a, b) are ALSO reported\n"
              f"*** on all {len(test_perts)} test perturbations (columns suffixed _all312). ***")

    preds, flags = load_methods(version)
    per_pert_rows, summary_rows = [], []
    method_rows: dict[str, list[dict]] = {}
    series: dict[str, dict[str, pd.Series]] = {}   # method -> quantity -> per-pert series
    for method, df in preds.items():
        assert list(df.columns) == genes or set(genes) <= set(df.columns), f"{method}: gene mismatch"
        df = df.reindex(columns=genes)
        rows_q = df.reindex(index=[p for p in Q if p in df.index])
        Dq = truth.loc[rows_q.index].to_numpy()
        idx_P = np.array([pos_P[p] for p in rows_q.index])
        B, BM, GM = beta_p[idx_P], beta_minus[idx_P], gamma_minus[idx_P]
        G = gamma_hep[idx_P].astype(np.float64)
        Dh = rows_q.to_numpy()
        ok = np.isfinite(Dh).all(1) & np.isfinite(Dq).all(1)
        # ---- template quantities (also on ALL test perts when Q is small) ----
        sets = [("q", rows_q.index[ok], Dh[ok], Dq[ok])]
        if len(Q) < 60:
            df_all = df.reindex(index=[p for p in test_perts if p in df.index])
            Dall_mask = df_all.notna().all(1).to_numpy() & truth.reindex(df_all.index).notna().all(1).to_numpy()
            sets.append(("all312", df_all.index[Dall_mask], df_all.to_numpy()[Dall_mask],
                         truth.loc[df_all.index[Dall_mask]].to_numpy()))
        qty_acc: dict[str, list] = {s[0]: {q: [] for q in QUANTITIES + ["tau", "tau_hat", "tvf_true"]} for s in sets}
        eps_stack = {s[0]: ([], []) for s in sets}
        for tagname, perts_, Dhx, Dqx in sets:
            Tc = T_train
            pref = corr_rows(Dhx - Tc, Dqx - Tc)
            tau = (Dqx @ Tc) / t_norm2
            tau_hat = (Dhx @ Tc) / t_norm2
            eps = Dqx - np.outer(tau, Tc)
            eps_hat = Dhx - np.outer(tau_hat, Tc)
            epc = corr_rows(eps_hat, eps)
            denom = np.where((Dhx ** 2).sum(1) > 0, (Dhx ** 2).sum(1), np.nan)
            tvf_hat = tau_hat ** 2 * t_norm2 / denom
            tvf_true = tau ** 2 * t_norm2 / np.where((Dqx ** 2).sum(1) > 0, (Dqx ** 2).sum(1), np.nan)
            comps = {"cg": G, "cb": B, "cbm": BM, "cgm": GM} if tagname == "q" else None
            rec = {"pref": pref, "epc": epc, "tau": tau, "tau_hat": tau_hat,
                   "tvf_hat": tvf_hat, "tvf_true": tvf_true}
            if comps is not None:
                # eps_hat IS delta_hat with T_train projected out -> the *_resid columns
                for cname, C in comps.items():
                    rec[f"corr_{cname}"] = corr_rows(Dhx, C)
                    rec[f"{cname}r"] = corr_rows(eps_hat, C)
            for q, vals in rec.items():
                qty_acc[tagname][q] = list(vals)
            for p_i, p in enumerate(perts_):
                row = {"version": version, "method": method, "perturbation": p, "set": tagname}
                row.update({q: vals[p_i] for q, vals in rec.items()})
                per_pert_rows.append(row)
                if tagname == "q":
                    method_rows.setdefault(method, []).append(row)
            eps_stack[tagname] = (eps_hat, eps)
        # ---- aggregate ----
        base = {"version": version, "method": method, "flag": flags.get(method, ""), "n_Q": int(ok.sum())}
        for q in sorted(qty_acc["q"]):  # every per-pert quantity computed above (medians/means)
            v = np.asarray(qty_acc["q"][q], dtype=float)
            v = v[np.isfinite(v)]
            base[f"{q}_median"] = float(np.median(v)) if v.size else np.nan
            base[f"{q}_mean"] = float(np.mean(v)) if v.size else np.nan
        tau_a = np.asarray(qty_acc["q"]["tau"], float)
        tau_h = np.asarray(qty_acc["q"]["tau_hat"], float)
        fin = np.isfinite(tau_a) & np.isfinite(tau_h)
        base["corr_tau_tauhat_across_perts"] = float(np.corrcoef(tau_a[fin], tau_h[fin])[0, 1]) if fin.sum() > 2 else np.nan
        eh, et = eps_stack["q"]
        base["corr_eps_pooled"] = float(np.corrcoef(eh.ravel(), et.ravel())[0, 1]) if eh.size else np.nan
        if len(Q) < 60:
            for q in ("pref", "epc", "tvf_hat"):
                v = np.asarray(qty_acc["all312"][q], float)
                v = v[np.isfinite(v)]
                base[f"{q}_median_all312"] = float(np.median(v)) if v.size else np.nan
        summary_rows.append(base)
        # per-pert series for paired stats (Q set only)
        ser = pd.DataFrame(method_rows.get(method, [])).set_index("perturbation") if method_rows.get(method) else None
        series[method] = ({q: ser[q].dropna() for q in QUANTITIES if q in ser} if ser is not None else {})
        print(f"  [{method}] n_Q={base['n_Q']} pref={base['pref_median']:.3f} cgmr={base['cgmr_median']:.3f} "
              f"cbr={base['cbr_median']:.3f} tau_corr={base['corr_tau_tauhat_across_perts']:.3f}")

    per_pert = pd.DataFrame(per_pert_rows)
    summary = pd.DataFrame(summary_rows)
    out = HERE / "tables"
    out.mkdir(exist_ok=True)
    per_pert.to_csv(out / f"attribution_per_pert_{version}.csv", index=False)
    summary.to_csv(out / f"attribution_main_{version}.csv", index=False)

    # ---- paired statistics per quantity, families = (version, quantity) ------------------------
    rows = []
    for q in QUANTITIES:
        for comp in COMPARATORS:
            if comp not in series:
                continue
            for m in sorted(series):
                if m == comp or q not in series[m]:
                    continue
                st = repo_stats.paired_difference(series[m][q], series[comp][q], n_boot=2000, seed=0)
                rows.append({"quantity": q, "comparator": comp, "method": m, **st})
    paired = pd.DataFrame(rows)
    if len(paired):
        # Holm within each declared family (quantity, comparator)
        holms = []
        for _, grp in paired.groupby(["quantity", "comparator"]):
            adj = repo_stats.holm(grp["p_raw"])
            holms.append(pd.Series(np.asarray(adj), index=grp.index))
        paired["p_holm"] = pd.concat(holms).reindex(paired.index).to_numpy()
    paired.to_csv(out / f"attribution_paired_{version}.csv", index=False)

    # ---- DEG-binned gamma-_ alignment figure ---------------------------------------------------
    panel = pd.read_csv(ROOT / "results/replogle_raw_hvg2000/"
                           "replogle_raw_test312_w2ema_3seeds_side_by_side_panel.csv")
    sub = panel[panel.report == "full"].set_index("perturbation")
    ndeg = sub[f"n_deg_{version}"]
    fig_data = []
    for m in BIN_METHODS:
        if m not in series or "cgmr" not in series[m]:
            continue
        s = series[m]["cgmr"]
        for p, v in s.items():
            if p in ndeg.index and np.isfinite(ndeg[p]):
                fig_data.append({"method": m, "perturbation": p, "n_deg": int(ndeg[p]), "cgmr": v})
    fd = pd.DataFrame(fig_data)
    fd.to_csv(out / f"gamma_alignment_by_deg_bin_points_{version}.csv", index=False)
    edges = [5, 20, 100, 500, np.inf]
    labels = ["5-19", "20-99", "100-499", "500+"]
    fd["bin"] = pd.cut(fd.n_deg, edges, right=False, labels=labels).astype(str)
    piv = fd.pivot_table(index="bin", columns="method", values="cgmr", aggfunc="median").reindex(labels)
    piv.to_csv(out / f"gamma_alignment_by_deg_bin_medians_{version}.csv")
    _plot_bins(fd, piv, labels, version)

    print(json.dumps({"version": version, "n_P": len(P), "n_Q": len(Q),
                      "methods": len(preds)}, indent=1))
    print("wrote", out / f"attribution_main_{version}.csv", "etc.")


def _plot_bins(fd: pd.DataFrame, piv: pd.DataFrame, labels: list[str], version: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.perturbation_direction.evaluation.evaluate import (  # noqa: E402
        GRID, SERIES, SURFACE, TEXT, TEXT_2, style_axes,
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    style_axes(ax)
    x = np.arange(len(labels))
    for i, m in enumerate([c for c in piv.columns]):
        color = SERIES[i % len(SERIES)]
        sub = fd[fd["method"] == m]
        jitter = (np.random.default_rng(0).random(len(sub)) - 0.5) * 0.5
        for xi, lab in zip(x, labels):
            s = sub[sub["bin"] == lab]
            if len(s):
                ax.scatter(xi + jitter[: len(s)], s.cgmr, s=10, color=color, alpha=0.35, linewidths=0,
                           edgecolors="none")
        ax.plot(x, piv[m].to_numpy(float), "-o", color=color, lw=2, ms=6, label=m, mec=SURFACE, mew=1.5)
    ax.axhline(0, color=TEXT_2, lw=1, ls=":")
    ax.set_xticks(x, [f"{l}\n(n={int((fd['bin']==l).sum()/max(fd['method'].nunique(),1))})" for l in labels])
    ax.set_xlabel("true DEGs per perturbation (target excluded)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("corr(prediction - template, gamma-HepG2^-)\nper perturbation", color=TEXT_2, fontsize=9)
    ax.set_title(f"Interaction recovery by perturbation strength ({version})", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(figdir / f"gamma_alignment_by_deg_bin_{version}.png", dpi=170)
    fig.savefig(figdir / f"gamma_alignment_by_deg_bin_{version}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None, choices=["filtered", "all"])
    args = ap.parse_args()
    for v in ([args.version] if args.version else ["filtered", "all"]):
        main(v)
