# RESULTS — Does the Zo-1 operator add anything over kNN / scLDM on my HepG2 benchmark?

**Verdict: yes, clearly.** A tiny closed-form operator (fit in seconds, no training) beats the
released scLDM checkpoint **and** the kNN baseline on all three scores — including the
knockdown-specific report — and lands at or above the split-half noise reference. The gain comes
from the **low-rank ridge transport term** (stage 2); per-gene diagonal rescaling alone helps
detection but not specificity. All numbers below: shared panel, `filtered` primary (paired stats:
`results/tables/zo1_paired_vs_knn_sclDM0.{md,csv}`; everything else:
`results/tables/zo1_extended_side_by_side*`; figures: `results/figures/`). Medians [95% bootstrap CI],
n≈189–191 perturbations. Pre-registration and leakage audit: `config/selection_rule.md`, `NOTES.md` §6.

## Main scores (filtered shared panel)

| method | full effect | knockdown-specific | detection AUROC |
|---|---|---|---|
| zo1_A1 transfer+intercept | 0.849 [0.835, 0.871] | 0.675 [0.660, 0.703] | 0.771 [0.754, 0.783] |
| zo1_A2 + diag rescale (μ=0.1) | 0.888 [0.878, 0.905] | 0.668 [0.650, 0.694] | 0.841 [0.834, 0.856] |
| **zo1_A3 paper defaults (μ=0.1, λ=10, r=128)** | **0.952 [0.942, 0.960]** | **0.850 [0.832, 0.865]** | **0.895 [0.887, 0.906]** |
| zo1_A3 val-selected (μ=1, λ=10, r=32) | 0.954 [0.938, 0.962] | 0.839 [0.825, 0.861] | 0.900 [0.890, 0.911] |
| kNN (frozen) | 0.938 [0.916, 0.950] | 0.820 [0.792, 0.833] | 0.879 [0.860, 0.892] |
| scLDM seed 0 (frozen) | 0.934 [0.913, 0.945] | 0.770 [0.730, 0.793] | 0.845 [0.823, 0.864] |
| split-half ceiling (frozen, n=154/155) | 0.966 [0.959, 0.969] | 0.849 [0.833, 0.874] | 0.879 [0.871, 0.891] |

Paired (Δ = operator − comparator, >0 favours operator; selected config; Holm within each report×version
over the four declared comparisons): **vs kNN** full +0.005 [+0.001, +0.015] p=4.5e-5, specific
+0.026 [+0.014, +0.046] p=4.6e-10, detection +0.015 [+0.009, +0.021] p=1.1e-9. **vs scLDM_s0** full
+0.011 p=9.9e-8, specific +0.062 [+0.047, +0.084] p=1.3e-18, detection +0.046 p=6.8e-28.
Per-knockdown win fractions of A3_selected: vs kNN 58% / 62% / 68%, vs scLDM_s0 66% / **81%** / **91%**
(full / specific / detection). Paper-default and val-selected rows are statistically indistinguishable
(val: four configs within 0.002 of the best specific score; the rule's tie-breaks picked μ=1, r=32 by
detection AUROC); conclusions do not depend on the choice.

## Answers

1. **Does the operator beat kNN on knockdown-specific direction and detection AUROC?** Yes on both:
   specific +0.026 (Holm p=4.6e-10), detection +0.015 (p=1.1e-9), plus full effect +0.005 (p=4.5e-5).
   It also beats scLDM seed 0 everywhere (specific +0.062, detection +0.046; wins on 81%/91% of
   perturbations). Unfiltered robustness version agrees and is slightly stronger (A3 full 0.963,
   specific 0.853, detection 0.897–0.899 vs kNN 0.940/0.808/0.872).
2. **Which ladder step contributes the gain?** Stage 2's low-rank correction. A1→A2 (diagonal
   rescale): full +0.039, detection +0.070, specific **−0.007**. A2→A3 (rank-truncated transport):
   full +0.064, **specific +0.182**, detection +0.054. Diagonal rescaling calibrates magnitudes
   (that is what detection rewards); the specific-direction gain needs the cross-gene coupling that
   W (rank ≤128, here effectively r=32–128) captures. The un-calibrated transfer analogue (A1) sits
   far below all learned methods on every report.
3. **How close to the split-half ceiling?** Full effect: 0.952 vs 0.966 — the operator closes roughly
   two thirds of the kNN→ceiling gap. Specific and detection: A3 *meets or exceeds* the ceiling row
   (0.850 vs 0.849; 0.895 vs 0.879). Caution (per METHODS.md g): that "ceiling" is a half-the-cells
   noise **reference**, not a bound — its DEGs carry sampling noise, so crossing it is possible and
   not evidence of super-human prediction.
4. **Where does it win/lose by DEG bin?** (`results/figures/deg_bins_*.png`, bins n=28/38/67/57.)
   A3_selected ≥ kNN in **every bin of every report**; the margin is largest exactly where the problem
   is hard — the 5–19-DEG bin (full 0.894 vs 0.842, specific 0.813 vs 0.750, detection 0.844 vs
   0.732) — and narrows in the 500+ bin (full 0.978 vs 0.976). Against scLDM_s0 it also leads in all
   bins except a near-tie at 500+ full (0.978 vs 0.972). No bin shows a loss to either comparator.

## Hygiene notes

* Fitting used only HepG2 **train** perturbations with ≥1 donor (906 filtered / 1478 all — identical
  sets to the kNN baseline's own library); hyperparameters were chosen on the 60 validation
  perturbations only, by a rule written before any result existed; the 312 test responses entered
  neither fit nor selection. Donor-less queries: **0** in val/test (the yb fallback fired zero times;
  it only excluded 62/1 fitting candidates). Gates: donor-analogues ≡ saved transfer parquet (≤5e-16),
  local rescoring ≡ frozen per-knockdown scores (9 tables, ≤7.2e-15), rebuilt panels ≡ committed
  panels, pre-existing table rows reproduce exactly (only Holm-adjusted p's move, because the family
  grows with the new rows — visible side-by-side in the extended tables).
* Reusable artefacts: merged per-knockdown scores `results/per_knockdown_scores_merged.csv`;
  all predictions/params under `predictions/`, `selection/`, `eval_zo1_<v>/`.
