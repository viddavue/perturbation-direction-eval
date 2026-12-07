"""DEG-count-binned figures for the Zo-1 ladder vs kNN / scLDM, in the house style.

Bins and plotting follow evaluate.py's own strength-stratified figure (STRENGTH_BINS -> labels
5-19 / 20-99 / 100-499 / 500+, one line per method, split-half ceiling dashed grey, chance line):
the drawing code below is a local clone of evaluate.plot_by_strength so the three reports can share
one style, including the changed-vs-unchanged report that evaluate.py does not plot. X values are
the truth's scored DEG counts per perturbation (committed panel CSV, n_deg_filtered -- the same
counts every method is stratified on, target gene excluded).

Panels: shared-panel membership per report from the committed panel CSV; metric restrictions
exactly as side_by_side applies them (>= 5 scored DEGs; unchanged report additionally >= 20
unchanged genes). Version: filtered (primary).

Outputs (results/ under this experiment dir):
  figures/deg_bins_{full,specific,unchanged}.png|.pdf     one report each
  figures/deg_bins_combined.png|.pdf                      the three reports side by side
  tables/deg_bin_medians.csv                              long form: report, method, bin, n, median

Usage: python make_figures.py [--version filtered]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.perturbation_direction.evaluation import stats  # noqa: E402
from experiments.perturbation_direction.evaluation.evaluate import (  # noqa: E402
    GRID, SERIES, STRENGTH_BINS, SURFACE, TEXT, TEXT_2, style_axes,
)
from experiments.perturbation_direction.evaluation import side_by_side as sbs  # noqa: E402

REPORTS = {"full": ("balanced_acc", ""), "specific": ("balanced_acc", "_specific"),
           "unchanged": ("detect_auroc", "_unchanged")}
PANEL_CSV = ROOT / "results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side_panel.csv"
METHODS = ["zo1_A1", "zo1_A2_selected", "zo1_A3_selected", "knn", "scLDM_s0"]
CEILING = "noise_ceiling_(split-half)"


def bin_labels():
    return [f"{lo}-{hi - 1}" if np.isfinite(hi) else f"{lo}+"
            for lo, hi in zip(STRENGTH_BINS[:-1], STRENGTH_BINS[1:])]


def load_frames(version: str) -> dict[str, dict[str, pd.DataFrame]]:
    frames = {}
    for ev_dir in (HERE / f"data/eval_{version}", HERE / f"eval_zo1_{version}"):
        f2, _ = sbs.read_eval(ev_dir)
        for report, mm in f2.items():
            frames.setdefault(report, {}).update(mm)
    return frames


def binned_medians(version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(method x bin median table per report dict, long-form csv frame)."""
    panel = pd.read_csv(PANEL_CSV)
    frames = load_frames(version)
    out, long_rows = {}, []
    for report, (metric, _suffix) in REPORTS.items():
        sub = panel[panel.report == report]
        shared = set(sub.perturbation[sub.shared == True])  # noqa: E712
        n_deg = sub.set_index("perturbation").loc[sorted(shared), f"n_deg_{version}"]
        bins = pd.cut(n_deg, STRENGTH_BINS, right=False, labels=bin_labels())
        methods = {m: f for m, f in frames.get(report, {}).items() if m in [*METHODS, CEILING]}
        row_table = {}
        for m, f in methods.items():
            f = f.loc[f.index.intersection(sorted(shared))]
            if report == "unchanged":
                f = f[f["n_unchanged"] >= 20]
            s = stats.usable(f, metric, 5)  # >= 5 scored DEGs, metric defined
            if s.empty:
                continue
            g = s.groupby(bins.reindex(s.index), observed=False)
            med = g.median()
            row_table[m] = med
            for b in med.index:
                long_rows.append({"report": report, "method": m, "bin": str(b),
                                  "n": int(g.size()[b]), "median": float(med[b])})
        out[report] = pd.DataFrame(row_table).T.reindex(columns=bin_labels())
    return out, pd.DataFrame(long_rows)


def draw(ax, table: pd.DataFrame, ylabel: str, title: str, bin_n: pd.Series | None = None):
    """Local clone of evaluate.plot_by_strength's drawing (same colours, ceiling, chance line)."""
    entities = list(dict.fromkeys(m for m in table.index if not m.startswith("noise ceiling")))
    order = [m for m in table.index if m.startswith("noise ceiling")] + entities
    x = np.arange(len(table.columns))
    for method in order:
        is_ceiling = method.startswith("noise ceiling")
        color = TEXT_2 if is_ceiling else SERIES[entities.index(method) % len(SERIES)]
        ax.plot(x, table.loc[method].to_numpy(), "--" if is_ceiling else "-", color=color, lw=2,
                marker="o", ms=11 if is_ceiling else 8, mec=SURFACE, mew=2, label=sbs.label(method),
                zorder=2 if is_ceiling else 3)
    ax.axhline(0.5, color=TEXT_2, lw=1, ls=":")
    ax.text(len(table.columns) - 1, 0.505, "chance", color=TEXT_2, fontsize=8, ha="right", va="bottom")
    style_axes(ax)
    ticks = list(table.columns)
    if bin_n is not None:
        ticks = [f"{b}\nn={int(bin_n.get(b, 0))}" for b in table.columns]
    ax.set_xticks(x, ticks)
    ax.set_xlabel("true DEGs per perturbation", color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    lowest = np.nanmin(table.to_numpy()) if table.size else 0.3
    ax.set_ylim(min(0.3, np.floor((lowest - 0.05) * 10) / 10), 1.0)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), labelcolor=TEXT_2)


YLABEL = {"full": "median balanced sign accuracy", "specific": "median balanced sign accuracy\n(perturbation-specific)",
          "unchanged": "median detect_auroc\n(|predicted effect| separates changed vs unchanged)"}
TITLE = {"full": "Full effect", "specific": "Perturbation-specific (shared response removed)",
         "unchanged": "Changed vs unchanged genes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="filtered")
    args = ap.parse_args()
    fig_dir, tab_dir = HERE / "results/figures", HERE / "results/tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    tables, long_df = binned_medians(args.version)
    long_df.to_csv(tab_dir / "deg_bin_medians.csv", index=False)
    panel = pd.read_csv(PANEL_CSV)
    sub = panel[(panel.report == "full") & (panel.shared == True)]  # noqa: E712
    bin_n = pd.cut(sub[f"n_deg_{args.version}"], STRENGTH_BINS, right=False, labels=bin_labels()).value_counts()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), facecolor=SURFACE)
    for ax, (report, (_metric, _sfx)) in zip(axes, REPORTS.items()):
        draw(ax, tables[report], YLABEL[report], TITLE[report], bin_n)
        fig_single, ax_single = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
        draw(ax_single, tables[report], YLABEL[report],
             f"{TITLE[report]} by perturbation strength ({args.version})", bin_n)
        fig_single.tight_layout()
        for ext in ("png", "pdf"):
            fig_single.savefig(fig_dir / f"deg_bins_{report}.{ext}", dpi=170)
        plt.close(fig_single)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"deg_bins_combined.{ext}", dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", fig_dir, "and", tab_dir / "deg_bin_medians.csv")
    print(pd.concat({r: t for r, t in tables.items()}, axis=1).to_string())


if __name__ == "__main__":
    main()
