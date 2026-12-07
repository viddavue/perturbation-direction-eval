"""Drive the repo's own evaluate.py over the Zo-1 ladder predictions, with gates.

Stages (each writes logs/<stage>.done; reruns skip finished stages):

  gate_filtered_test  re-score the SAVED knn / transfer / generic baseline parquets of the filtered
                      version with the LOCAL checkout and compare every per-knockdown metric against
                      the scores produced by the server run (data/eval_filtered). Any difference > 1e-12
                      stops the pipeline: it would mean the local code no longer reproduces the frozen
                      numbers and nothing downstream could be trusted.
  val_grid_<v>        score all ladder/grid predictions (A1 + 3x A2 + 36x A3) on truth_<v>_val with the
                      frozen pipeline's exact evaluate.py flags -> evalsel_<v>/
  select_<v>          apply the pre-registered rule (config/selection_rule.md) to the val summaries;
                      write selection/selection_<v>.json and the canonical final predictions
                      (zo1_A1, zo1_A2_default, zo1_A2_selected, zo1_A3_default, zo1_A3_selected)
  test_eval_<v>       score the five final predictions on truth_<v>_test -> eval_zo1_<v>/

Usage: python score_all.py [--stages a,b,c] [--force]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from fit_predict import LAMS, MUS, RANKS, config_names  # noqa: E402
from experiments.perturbation_direction.evaluation import stats as repo_stats  # noqa: E402

PY = "/home/david/anaconda3/envs/scldm/bin/python"
EVALUATE = ROOT / "experiments/perturbation_direction/evaluation/evaluate.py"
LOGS = HERE / "logs"
# frozen pipeline flags (replogle_raw_eval.yaml -> evaluate section), verbatim
COMMON = [
    "--exclude-target", "--min-degs", "5", "--eps", "0.0", "--seed", "0",
    "--unchanged-max-effect", "0.05", "--unchanged-min-padj", "0.5", "--min-unchanged", "20",
]
SUFFIXES = {"full": "", "specific": "_specific", "unchanged": "_unchanged"}


def log_cmd(stage: str, cmd: list[str]) -> None:
    with open(LOGS / "score_log.jsonl", "a") as f:
        f.write(json.dumps({"stage": stage, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "cmd": cmd}) + "\n")


def run(stage: str, cmd: list[str], force: bool = False) -> None:
    marker = LOGS / f"{stage}.done"
    if marker.exists() and not force:
        print(f"[skip] {stage}")
        return
    LOGS.mkdir(exist_ok=True)
    marker.unlink(missing_ok=True)
    t0 = time.time()
    log_cmd(stage, cmd)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (LOGS / f"{stage}.log").write_text(proc.stdout + "\n=== stderr ===\n" + proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"{stage} FAILED (exit {proc.returncode}); see {LOGS / (stage + '.log')}\n{proc.stderr[-2000:]}")
    marker.write_text(f"secs={time.time() - t0:.1f}\n")
    print(f"[ok] {stage} ({time.time() - t0:.0f}s)")


def evaluate_cmd(truth_dir: pathlib.Path, baselines: dict[str, pathlib.Path], out_dir: pathlib.Path,
                 version: str) -> list[str]:
    cmd = [PY, str(EVALUATE), "--truth-dir", str(truth_dir)]
    # ONE --baseline flag with all NAME=PATH pairs: argparse keeps only the last occurrence of a
    # repeated nargs="*" option, so repeating the flag would silently drop every method but one.
    if baselines:
        cmd += ["--baseline"] + [f"{name}={path}" for name, path in baselines.items()]
    cmd += ["--specific-ref", str(HERE / "data" / f"baselines_{version}/delta_generic.parquet")]
    cmd += COMMON + ["--out-dir", str(out_dir)]
    return cmd


# --------------------------------------------------------------------------- stage: gate
def gate_filtered_test(force: bool) -> None:
    base = HERE / "data" / "baselines_filtered"
    saved = HERE / "data/eval_filtered"
    ours = HERE / "eval_gate_filtered"
    names = {"knn": base / "delta_knn.parquet", "transfer": base / "delta_transfer.parquet",
             "generic": base / "delta_generic.parquet"}
    run("gate_filtered_test", evaluate_cmd(HERE / "data/truth_filtered_test", names, ours, "filtered"), force)

    worst, compared, diffs = 0.0, 0, []

    def max_abs_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
        """NaN-safe max |a-b| over cells where at least one side is finite (NaN patterns asserted equal)."""
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        finite = np.isfinite(x) | np.isfinite(y)
        return float(np.abs(x[finite] - y[finite]).max()) if finite.any() else 0.0

    # expected tables: every (report, method) pair, except generic's documented drop from the specific
    # report (its residual against itself is ~0, evaluate.py excludes pure shared-response predictions)
    expected = {(r, m) for r in SUFFIXES for m in names} - {("specific", "generic")}
    for report, suffix in SUFFIXES.items():
        for m in names:
            a_path = saved / f"per_perturbation{suffix}" / f"{m}.csv"
            b_path = ours / f"per_perturbation{suffix}" / f"{m}.csv"
            if (report, m) not in expected:
                assert not b_path.exists(), f"{report}/{m}: should not have been scored"
                continue
            assert b_path.exists(), f"{report}/{m}: rescoring did not produce {b_path.name}"
            a, b = pd.read_csv(a_path, index_col=0), pd.read_csv(b_path, index_col=0)
            assert list(a.index) == list(b.index), f"{report}/{m}: perturbation sets differ"
            common_cols = [c for c in a.columns if c in b.columns]
            assert len(common_cols) == len(a.columns) == len(b.columns), f"{report}/{m}: column sets differ"
            # NaN patterns must agree (metrics undefined in exactly the same places)
            assert bool((a[common_cols].isna() == b[common_cols].isna()).all().all()), \
                f"{report}/{m}: NaN pattern differs between saved and rescoring"
            d = max_abs_diff(a[common_cols], b[common_cols])
            assert np.isfinite(d), f"{report}/{m}: non-finite difference"
            worst, compared = max(worst, d), compared + 1
            diffs.append((report, m, d))
    # the split-half ceiling row comes from the truth dir and must reproduce as well
    a = pd.read_csv(saved / "per_perturbation/noise_ceiling_(split-half).csv", index_col=0)
    b = pd.read_csv(ours / "per_perturbation/noise_ceiling_(split-half).csv", index_col=0)
    assert (a.isna() == b.isna()).all().all(), "ceiling: NaN pattern differs"
    d = max_abs_diff(a, b[a.columns.intersection(b.columns)])
    worst, compared = max(worst, d), compared + 1
    diffs.append(("full", "noise_ceiling", d))
    report = {"tables_compared": compared, "max_abs_diff": worst,
              "pass": bool(compared >= 7 and worst <= 1e-12),
              "per_table_max_abs_diff": {f"{r}/{m}": x for r, m, x in diffs}}
    (LOGS / "gate_result.json").write_text(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit(f"GATE FAILED: local evaluate.py does not reproduce the saved scores "
                         f"(max abs diff {worst:g}); inspect {LOGS / 'gate_result.json'}")
    print(f"[gate] local rescoring reproduces the saved per-knockdown scores "
          f"({compared} tables, max abs diff {worst:.2e})")


# --------------------------------------------------------------------------- stage: val grid
VAL_CHUNK = 10  # evaluate.py's plot caps at len(SERIES)=12 entities incl. ceiling; chunks stay under it


def _val_baseline_chunks(version: str) -> list[list[tuple[str, pathlib.Path]]]:
    preds = sorted((HERE / "predictions" / version / "val").glob("*.parquet"))
    assert len(preds) == 40, f"expected 40 val prediction files, got {len(preds)}"
    items = [(p.stem, p) for p in preds]
    return [items[i:i + VAL_CHUNK] for i in range(0, len(items), VAL_CHUNK)]


def val_grid(version: str, force: bool) -> None:
    """Score the val grid in chunks: one evaluate.py call per <=10 baselines, each into its own dir.

    (A single 40-baseline call would crash evaluate.plot_by_strength AFTER writing the direction
    tables but BEFORE the specific/unchanged reports; chunking keeps every report complete without
    touching evaluate.py. Selection reads the per-knockdown CSVs, whose medians follow the same
    convention as summary.csv -- stats.usable over n_deg >= min_degs.)
    """
    chunks = _val_baseline_chunks(version)
    for ci, chunk in enumerate(chunks):
        baselines = dict(chunk)
        run(f"val_grid_{version}_c{ci}",
            evaluate_cmd(HERE / f"data/truth_{version}_val", baselines,
                         HERE / f"evalsel_{version}" / f"chunk{ci}", version), force)


def val_frames(version: str) -> dict[str, dict[str, pd.DataFrame]]:
    """Merge the per-knockdown frames of every val chunk: {report_suffix: {method: frame}}."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for chunk_dir in sorted((HERE / f"evalsel_{version}").glob("chunk*")):
        for suffix in SUFFIXES.values():
            d = chunk_dir / f"per_perturbation{suffix}"
            if not d.is_dir():
                continue
            for f in d.glob("*.csv"):
                out.setdefault(suffix, {})[f.stem] = pd.read_csv(f, index_col=0)
    return out


# --------------------------------------------------------------------------- stage: selection
TIE_TOL = 0.002
MIN_DEGS_VAL, MIN_UNCHANGED_VAL = 5, 20  # the frozen pipeline's flags


def _median_frame(frame: pd.DataFrame, metric: str, *, unchanged_report: bool = False) -> tuple[float, int]:
    """Median over the report's panel in evaluate.py's summarize convention (repo stats.usable)."""
    f = frame[frame["n_unchanged"] >= MIN_UNCHANGED_VAL] if unchanged_report else frame
    s = repo_stats.usable(f, metric, MIN_DEGS_VAL)
    return (float(s.median()) if len(s) else float("nan")), int(len(s))


def select(version: str, force: bool) -> None:
    sel_dir = HERE / "selection"
    sel_dir.mkdir(exist_ok=True)
    out_json = sel_dir / f"selection_{version}.json"
    if out_json.exists() and not force:
        print(f"[skip] select_{version}")
        return
    frames = val_frames(version)
    for suffix in SUFFIXES.values():
        assert frames.get(suffix), f"no per-knockdown frames for suffix {suffix!r} in evalsel_{version}"
    registry = {name: (level, mu, lam, rank) for name, level, mu, lam, rank in config_names()}
    candidates = []
    for name, (level, mu, lam, rank) in registry.items():
        if level != "A3":
            continue
        spec, n_spec = _median_frame(frames["_specific"][name], "balanced_acc")
        det, n_det = _median_frame(frames["_unchanged"][name], "detect_auroc", unchanged_report=True)
        full, n_full = _median_frame(frames[""][name], "balanced_acc")
        candidates.append({
            "name": name, "mu": mu, "lam": lam, "rank": rank,
            "specific_balanced_acc_median": spec, "detect_auroc_median": det,
            "full_balanced_acc_median": full, "n_specific": n_spec, "n_detect": n_det, "n_full": n_full,
        })
    df = pd.DataFrame(candidates)
    best_spec = df.specific_balanced_acc_median.max()
    eligible = df[df.specific_balanced_acc_median >= best_spec - TIE_TOL]
    # lexicographic key: maximise detect, then full; prefer smaller rank, lambda, mu among near-ties
    chosen = eligible.assign(key_rank=-eligible["rank"], key_lam=-eligible["lam"],
                             key_mu=-eligible["mu"]).sort_values(
        ["detect_auroc_median", "full_balanced_acc_median", "key_rank", "key_lam", "key_mu"],
        ascending=False).iloc[0]
    mu_star = float(chosen["mu"])

    finals = {  # canonical name -> source grid file (same for val and test)
        "zo1_A1": "zo1_A1",
        "zo1_A2_default": "zo1_A2_mu0p1",
        "zo1_A2_selected": f"zo1_A2_mu{mu_star:g}".replace(".", "p"),
        "zo1_A3_default": f"zo1_A3_mu0p1_lam10_r128",
        "zo1_A3_selected": f"zo1_A3_mu{mu_star:g}_lam{chosen['lam']:g}_r{int(chosen['rank'])}".replace(".", "p"),
    }
    fin = HERE / "predictions" / version / "final"
    fin.mkdir(parents=True, exist_ok=True)
    for which in ("val", "test"):
        for canon, src in finals.items():
            shutil.copyfile(HERE / "predictions" / version / which / f"{src}.parquet",
                            fin / f"{canon}.parquet")
    record = {
        "version": version, "rule": "config/selection_rule.md (pre-registered 2026-12-06, before any val result)",
        "tie_tolerance": TIE_TOL, "n_candidates": len(df),
        "best_specific_median": float(best_spec), "n_eligible_within_tol": int(len(eligible)),
        "chosen": {k: (float(chosen[k]) if k in ("mu", "lam") else int(chosen[k]) if k == "rank" else chosen[k])
                   for k in ("name", "mu", "lam", "rank", "specific_balanced_acc_median",
                             "detect_auroc_median", "full_balanced_acc_median")},
        "mu_star_for_A2": mu_star, "finals_map": finals,
        "candidates": json.loads(df.to_json(orient="records")),
        "val_panel_note": "medians over validation perturbations passing each report's panel filter "
                          "(>= 5 scored DEGs; unchanged report additionally >= 20 unchanged genes)",
    }
    out_json.write_text(json.dumps(record, indent=1))
    (HERE / "logs" / f"select_{version}.done").write_text("ok\n")
    print(f"[select] {version}: chosen {record['chosen']['name']} "
          f"(specific {record['chosen']['specific_balanced_acc_median']:.4f}, "
          f"detect {record['chosen']['detect_auroc_median']:.4f}, full {record['chosen']['full_balanced_acc_median']:.4f}); "
          f"eligible within {TIE_TOL}: {record['n_eligible_within_tol']}")


# --------------------------------------------------------------------------- stage: test eval
def test_eval(version: str, force: bool) -> None:
    fin = HERE / "predictions" / version / "final"
    baselines = {p.stem: p for p in sorted(fin.glob("*.parquet"))}
    assert set(baselines) == {"zo1_A1", "zo1_A2_default", "zo1_A2_selected", "zo1_A3_default", "zo1_A3_selected"}
    run(f"test_eval_{version}",
        evaluate_cmd(HERE / f"data/truth_{version}_test", baselines, HERE / f"eval_zo1_{version}", version), force)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=None, help="comma list; default: all in order")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    all_stages = (["gate_filtered_test"]
                  + [s for v in ("filtered", "all") for s in (f"val_grid_{v}", f"select_{v}", f"test_eval_{v}")])
    wanted = args.stages.split(",") if args.stages else all_stages
    unknown = set(wanted) - set(all_stages)
    if unknown:
        raise SystemExit(f"unknown stages {sorted(unknown)}; known: {all_stages}")
    for stage in wanted:  # keep the declared order regardless of CLI order
        for s in all_stages:
            if s != stage:
                continue
            if s == "gate_filtered_test":
                gate_filtered_test(args.force)
            elif s.startswith("val_grid_"):
                val_grid(s.removeprefix("val_grid_"), args.force)
            elif s.startswith("select_"):
                select(s.removeprefix("select_"), args.force)
            elif s.startswith("test_eval_"):
                test_eval(s.removeprefix("test_eval_"), args.force)


if __name__ == "__main__":
    main()
