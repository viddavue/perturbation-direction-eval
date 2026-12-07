"""Extended main table + focused paired comparisons + merged per-knockdown scores.

Everything statistical comes from the repo's own modules (evaluation.stats, evaluation.side_by_side);
nothing is reimplemented. The saved (server) eval dirs and the new eval_zo1_* dirs are merged in
memory, so the shared panel, medians, bootstrap CIs and paired tests follow the frozen conventions
exactly (percentile bootstrap over perturbations, 2,000 resamples, seed 0; two-sided Wilcoxon
signed-rank; Holm within each declared family).

Gates
  * panel identity: the panel rebuilt from the merged frames must equal the committed
    results/replogle_raw_hvg2000/*_side_by_side_panel.csv (same shared sets, same n_deg per version);
  * table identity: every row that exists in the committed tables (all methods except the new zo1_*
    ones) must reproduce exactly -- n, median, CI, paired diff/CI and p_raw (p_holm may move because
    the Holm family grows with the new rows; that is expected and is reported, not hidden).

Outputs (results/ under this experiment dir)
  tables/zo1_extended_side_by_side.{md,csv}          main Table-2 format, new rows added (+_specific,
                                                     _unchanged, _long, _panel)
  tables/zo1_paired_vs_knn_sclDM0.{md,csv}           Table-3-style focused paired comparisons
  tables/zo1_paired_extended.{csv}                   appendix: A1/A2_default/A3_default too
  tables/zo1_win_fractions.csv                       per-knockdown win/tie/loss fractions of A3_selected
  per_knockdown_scores_merged.csv                    every method's every per-knockdown metric, long form

Usage: python make_tables.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.perturbation_direction.evaluation import side_by_side as sbs  # noqa: E402
from experiments.perturbation_direction.evaluation import stats  # noqa: E402

VERSIONS = ["filtered", "all"]
PRIMARY = "filtered"
REFERENCE = "scLDM_s0"
COMPARATORS = ["knn", REFERENCE]
FOCUSED = ["zo1_A2_selected", "zo1_A3_selected"]
EXTENDED_EXTRA = ["zo1_A1", "zo1_A2_default", "zo1_A3_default"]
METRIC = {"full": "balanced_acc", "specific": "balanced_acc", "unchanged": "detect_auroc"}
MIN_DEGS, MIN_UNCHANGED, N_BOOT, SEED = 5, 20, 2000, 0
COMMITTED_PANEL = ROOT / "results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side_panel.csv"
COMMITTED_WIDE = {
    "full": ROOT / "results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side.csv",
    "specific": ROOT / "results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side_specific.csv",
    "unchanged": ROOT / "results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side_unchanged.csv",
}
NEW_STEMS_PREFIX = "zo1_"


def load_merged():
    """{version: {report: {method: frame}}} + manifests, merging saved and new eval dirs."""
    evals, manifests, unchanged_settings = {}, {}, {}
    for v in VERSIONS:
        frames, meth = {}, []
        for ev_dir in (HERE / f"data/eval_{v}", HERE / f"eval_zo1_{v}"):
            f2, m2 = sbs.read_eval(ev_dir)
            for report, mm in f2.items():
                clash = set(frames.get(report, {})) & set(mm)
                for stem in sorted(clash):
                    # evaluate.py re-derives the split-half ceiling row from the truth dir in every run;
                    # if both dirs hold it they must agree -- keep the saved one, drop the duplicate
                    a, b = frames[report][stem], mm[stem]
                    assert list(a.index) == list(b.index) and [c for c in a.columns if c in b.columns], \
                        f"{ev_dir}: schema clash on {stem}"
                    cols = [c for c in a.columns if c in b.columns]
                    assert bool((a[cols].isna() == b[cols].isna()).all().all()), f"{ev_dir}: NaN clash on {stem}"
                    import numpy as _np
                    x, y = a[cols].to_numpy(float), b[cols].to_numpy(float)
                    fin = _np.isfinite(x) | _np.isfinite(y)
                    assert not fin.any() or _np.abs(x[fin] - y[fin]).max() < 1e-12, \
                        f"{ev_dir}: ceiling frame differs on {stem}"
                    del mm[stem]
                frames.setdefault(report, {}).update(mm)
            if ev_dir.name.startswith("eval_") and not ev_dir.name.startswith("eval_zo1"):
                mj = json.loads((ev_dir / "methods.json").read_text())
                unchanged_settings[v] = mj.get("unchanged")
            meth += m2
        evals[v], manifests[v] = frames, meth
    return evals, manifests, unchanged_settings


def gate_panels_and_tables(evals, result):
    """Panel and table identity against the committed frozen tables."""
    out = {}
    committed = pd.read_csv(COMMITTED_PANEL)
    for report in METRIC:
        mine = result["panel"][result["panel"].report == report].set_index("perturbation")
        theirs = committed[committed.report == report].set_index("perturbation")
        assert set(mine.index) == set(theirs.index), f"{report}: panel perturbation sets differ"
        for col_pair in [("n_deg_filtered", "n_deg_filtered"), ("n_deg_all", "n_deg_all")]:
            d = (mine[col_pair[0]] - theirs[col_pair[1]]).abs()
            assert float(d.max(skipna=True) or 0.0) < 1e-12, f"{report}: n_deg_{col_pair[1]} differs"
        shared_mine = set(mine.index[mine.shared == True])  # noqa: E712
        shared_theirs = set(theirs.index[theirs.shared == True])  # noqa: E712
        assert shared_mine == shared_theirs, f"{report}: shared panel differs"
        out[f"panel_{report}"] = {"shared_n": len(shared_mine), "identical": True}

        # wide-table identity for the pre-existing rows
        wide_new = sbs.wide(result["long"], report, VERSIONS).reset_index()
        wide_old = pd.read_csv(COMMITTED_WIDE[report])
        cols = ["status", "n", "median", "ci_low", "ci_high", "n_paired", "diff", "diff_ci_low",
                "diff_ci_high", "p_raw", "n_own", "median_own", "ci_low_own", "ci_high_own"]
        old_rows = wide_old[~wide_old.method.str.startswith(NEW_STEMS_PREFIX)]
        worst = {}
        for _, r_old in old_rows.iterrows():
            m = r_old.method
            row_new = wide_new[wide_new.method == m]
            assert len(row_new) == 1, f"{report}/{m}: missing in rebuilt table"
            r_new = row_new.iloc[0]
            for v in VERSIONS:
                for c in cols:
                    a, b = r_old.get(f"{v}_{c}"), r_new.get(f"{v}_{c}")
                    if isinstance(a, float) and np.isnan(a):
                        continue
                    if c == "status":
                        assert a == b, f"{report}/{m}/{v}.status: {a} != {b}"
                    else:
                        a, b = float(a), float(b)
                        if np.isnan(a) or np.isnan(b):
                            assert np.isnan(a) == np.isnan(b), f"{report}/{m}/{v}.{c}: NaN pattern differs ({a} vs {b})"
                            continue
                        d = abs(a - b)
                        worst[c] = max(worst.get(c, 0.0), d)
                        assert d <= 1e-12, f"{report}/{m}/{v}.{c}: {a} != {b}"
        out[f"table_{report}"] = {"max_abs_diff_excluding_p_holm": worst, "rows_checked": len(old_rows)}
    return out


def series_for(frames_report: dict[str, pd.DataFrame], panel: set[str], report: str, method: str) -> pd.Series:
    """One method's per-knockdown series on the shared panel, following side_by_side's restrictions."""
    f = frames_report[method]
    f = f.loc[f.index.intersection(sorted(panel))]
    if report == "unchanged":
        f = f[f["n_unchanged"] >= MIN_UNCHANGED]
    return stats.usable(f, METRIC[report], MIN_DEGS)


def main():
    tables = HERE / "results/tables"
    tables.mkdir(parents=True, exist_ok=True)
    evals, manifests, unchanged_settings = load_merged()
    result = sbs.side_by_side(
        evals, manifests, reference=REFERENCE, metric="balanced_acc", unchanged_metric="detect_auroc",
        min_degs=MIN_DEGS, min_unchanged=MIN_UNCHANGED, n_boot=N_BOOT, seed=SEED,
    )
    gates = gate_panels_and_tables(evals, result)

    # ---- extended main table (Table 2 format, new rows added) --------------------------------
    title = ("Replogle HepG2 test perturbations: Zo-1 operator ladder added to the raw-rebuild "
             "side-by-side (filtered | all)")
    md = sbs.markdown(result, primary=PRIMARY, title=title, min_degs=MIN_DEGS, n_boot=N_BOOT, seed=SEED,
                      min_unchanged=MIN_UNCHANGED, unchanged=unchanged_settings)
    (tables / "zo1_extended_side_by_side.md").write_text(md)
    for report, name in [("full", ""), ("specific", "_specific"), ("unchanged", "_unchanged")]:
        sbs.wide(result["long"], report, VERSIONS).to_csv(tables / f"zo1_extended_side_by_side{name}.csv")
    result["long"].to_csv(tables / "zo1_extended_side_by_side_long.csv", index=False)
    result["panel"].to_csv(tables / "zo1_extended_side_by_side_panel.csv", index=False)

    # ---- focused paired comparisons (Table 3 format) ------------------------------------------
    panels = {report: set(result["panel"].loc[(result["panel"].report == report) & (result["panel"].shared),
                                              "perturbation"]) for report in METRIC}

    def paired_table(methods):
        rows = []
        for report in METRIC:
            frames = {v: evals[v][report] for v in VERSIONS if evals[v].get(report)}
            # Holm family per (report, version): the declared method x comparator comparisons
            for v in VERSIONS:
                if v not in frames:
                    continue
                ser = {}
                for m in [*methods, *COMPARATORS]:
                    try:
                        ser[m] = series_for(frames[v], panels[report], report, m)
                    except KeyError:
                        continue
                fam = [(m, c) for m in methods for c in COMPARATORS if m in ser and c in ser]
                ps = {}
                for m, c in fam:
                    st = stats.paired_difference(ser[m], ser[c], n_boot=N_BOOT, seed=SEED)  # diff = m - c
                    ps[(m, c)] = st
                holm = stats.holm(pd.Series({f"{m}|{c}": st["p_raw"] for (m, c), st in ps.items()}))
                for (m, c), st in ps.items():
                    rows.append({"report": report, "version": v, "method": m, "comparator": c,
                                 "direction": f"{m} - {c} (>0: {sbs.label(m)} better)", **st,
                                 "p_holm": float(holm[f"{m}|{c}"])})
        return pd.DataFrame(rows)

    focused = paired_table(FOCUSED)
    focused.to_csv(tables / "zo1_paired_vs_knn_sclDM0.csv", index=False)
    extended = paired_table([*FOCUSED, *EXTENDED_EXTRA])
    extended.to_csv(tables / "zo1_paired_extended.csv", index=False)

    lines = ["# Zo-1 operator vs kNN and scLDM seed 0 (paired, shared panel)", "",
             "Delta = method - comparator on the perturbations both score (> 0 favours the Zo-1 row). "
             "95% percentile bootstrap CI over perturbations (2,000 resamples, seed 0); p = two-sided "
             "Wilcoxon signed-rank; Holm within each (report, version) over the four declared comparisons "
             "(zo1_A2_selected / zo1_A3_selected x knn / scLDM_s0).", ""]
    hdr = "| report | method | comparator |" + "".join(
        f" {v} n | {v} delta [95% CI] | {v} p raw / Holm |" for v in VERSIONS)
    lines += [hdr, "|---|---|---|" + "---:|---|---|" * len(VERSIONS)]
    for report in METRIC:
        for m in FOCUSED:
            for c in COMPARATORS:
                cells = [report, sbs.label(m), sbs.label(c)]
                for v in VERSIONS:
                    r = focused[(focused.report == report) & (focused.version == v)
                                & (focused.method == m) & (focused.comparator == c)]
                    if r.empty:
                        cells += ["—", "—", "—"]
                    else:
                        r = r.iloc[0]
                        cells += [str(int(r.n)), f"{r.median_difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]",
                                  f"{r.p_raw:.2g} / {r.p_holm:.2g}"]
                lines.append("| " + " | ".join(cells) + " |")
    (tables / "zo1_paired_vs_knn_sclDM0.md").write_text("\n".join(lines) + "\n")

    # ---- win fractions -------------------------------------------------------------------------
    wins = []
    for report in METRIC:
        for v in VERSIONS:
            frames = evals[v].get(report)
            if not frames:
                continue
            panel = panels[report]
            for m in ["zo1_A3_selected", "zo1_A2_selected", "zo1_A1"]:
                if m not in frames:
                    continue
                s = series_for(frames, panel, report, m)
                for c in COMPARATORS:
                    o = series_for(frames, panel, report, c)
                    common = s.index.intersection(o.index)
                    d = (s[common] - o[common]).dropna()
                    wins.append({"report": report, "version": v, "method": m, "comparator": c,
                                 "n": int(len(d)), "win_frac": float((d > 0).mean()), "tie_frac": float((d == 0).mean()),
                                 "loss_frac": float((d < 0).mean()),
                                 "median_diff": float(d.median()) if len(d) else np.nan})
    win_df = pd.DataFrame(wins)
    win_df.to_csv(tables / "zo1_win_fractions.csv", index=False)

    # ---- merged raw per-knockdown scores (reusable by later experiments) ------------------------
    long_rows = []
    for v in VERSIONS:
        for report, frames in evals[v].items():
            for method, f in frames.items():
                g = f.reset_index().rename(columns={f.index.name or "index": "perturbation"})
                g.insert(0, "report", report)
                g.insert(0, "version", v)
                long_rows.append(g)
    merged = pd.concat(long_rows, ignore_index=True)
    merged.to_csv(HERE / "results/per_knockdown_scores_merged.csv", index=False)

    gates["counts"] = {"merged_rows": int(len(merged)), "methods_per_version": {v: sorted(evals[v]["full"]) for v in VERSIONS}}
    (HERE / "results/tables_gates.json").write_text(json.dumps(gates, indent=1, default=str))
    print(json.dumps({k: v for k, v in gates.items() if k.startswith("panel")}, indent=1))
    print("wrote", tables, "and", HERE / "results/per_knockdown_scores_merged.csv")


if __name__ == "__main__":
    main()
