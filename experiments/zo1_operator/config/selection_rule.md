# Pre-registered hyperparameter selection rule (written BEFORE any validation result was inspected)

Date written: 2026-12-06 (before `fit_predict.py` / any scoring run; see file mtime and git history).

## Candidates

For each version v ∈ {filtered, all} independently, the Zo-1 operator (level A3) is fitted on the
HepG2 TRAINING perturbations with ≥ 1 donor measurement (never validation/test responses), over the
grid

    mu  ∈ {0.01, 0.1, 1}          (stage-1 diagonal ridge penalty)
    lam ∈ {1, 10, 100}            (stage-2 ridge penalty)
    r   ∈ {32, 64, 128, 256}      (low-rank truncation)

= 36 configurations. The paper defaults (mu=0.1, lam=10, r=128) are inside the grid and are ALSO
reported separately as `zo1_A3_default`; the grid-selected configuration is reported as
`zo1_A3_selected`. Level A1 has no hyperparameters. Level A2 (diagonal only) is scored at
mu ∈ {0.01, 0.1, 1}; `zo1_A2_default` uses mu=0.1, `zo1_A2_selected` uses the mu of the selected A3
configuration (stage 1 is nested in the operator).

## Scoring for selection

Every candidate is predicted on the 60 VALIDATION perturbations of the split
(`experiments/perturbation_direction/data/splits/replogle_val60.json`) and scored with the repo's
own `evaluate.py` (identical flags to the frozen pipeline: --exclude-target --min-degs 5 --eps 0
--seed 0 --unchanged-max-effect 0.05 --unchanged-min-padj 0.5 --min-unchanged 20,
--specific-ref baselines_<v>/delta_generic.parquet) against `truth_<v>_val`. No test perturbation
or test response enters fitting or selection anywhere.

Headline statistics read from the val runs (medians over validation perturbations passing the
report's own panel filters, exactly as evaluate.py writes them):

    specific = summary_specific.csv  -> balanced_acc_median   (PRIMARY endpoint)
    detect   = summary_unchanged.csv -> detect_auroc_median
    full     = summary.csv           -> balanced_acc_median

Rationale for the primary endpoint: the knockdown-specific report is the one the Zo-1 claim is about
(cross-context transport of the perturbation-specific response after removing the shared HepG2
response), and it is where the existing baselines differ most. Declared before looking at numbers.

## Decision rule

    best_specific = max over candidates of `specific`
    eligible      = {candidates with specific >= best_specific - 0.002}
    chosen        = argmax over eligible of the lexicographic key
                     (detect, full, -r, -lam, -mu)      [maximise detect, then full;
                      among exact ties prefer smaller rank, then smaller lambda, then smaller mu]

The rule is applied separately per version (filtered, all); the filtered choice drives the primary
analysis. Ties/near-ties within 0.002 on the primary endpoint are considered equivalent, and the
remaining keys break them deterministically.

## What is NOT tuned

* the fitting set (HepG2 train perts with ≥ 1 donor; repo's effect caches, ≥ 20 cells/pert);
* the donor analogue definition (uniform mean over K562/RPE1/Jurkat effects, as in the repo's
  `transfer` baseline — verified identical to the saved delta_transfer.parquet);
* the evaluation, panels, statistics (repo code, unmodified);
* the guidance/config choices of scLDM (frozen: w2_ema; nothing re-chosen here).
