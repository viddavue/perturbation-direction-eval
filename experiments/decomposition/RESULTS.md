# RESULTS — component decomposition & calibration-size curves (HepG2 transport)

Setup: balanced tensor over P = perturbations measured in all four lines (|P| = 638 filtered / 1444
all — see NOTES §3 for the flagged comparison to the paper's 638); attribution on Q = P ∩ test
(180 filtered / 255 all of the 312 test perturbations; ≥ 60, so the spec's fallback clause did not
trigger). Full definitions, flags (circular/degenerate/GT-derived methods) and leakage audit: NOTES.md.
Numbers below: medians over Q unless stated; paired tests vs scLDM_s0 / kNN via repo `stats.py`
(Holm within each quantity × comparator family). Tables: `tables/attribution_*_{filtered,all}.csv`.

## (i) Do scLDM, kNN and the operator recover γ⁻ beyond transfer? — **No meaningful recovery by anyone.**

Interaction alignment corr(δ̂ − template-projection, γ⁻_HepG2), filtered (all):

| method | cgmr filtered | cgmr all | pref filtered | τ-corr | note |
|---|---:|---:|---:|---:|---|
| ceiling_halfB (GT diagnostic) | **+0.598** (+0.595) | | 0.817 | 0.975 | half-B real effect: signal IS recoverable at half-cell noise |
| knn | **+0.059** (+0.067) | ← best predictor | 0.156 | 0.677 | tiny but significantly > scLDM/transfer |
| scLDM_s0 | −0.006 (+0.012) | | 0.483 | 0.850 | ≈ zero |
| zo1_A3_selected | −0.118 (−0.064) | | **0.557** | **0.865** | best overall-shape prediction, worst-but-two γ |
| transfer | −0.339 (−0.346) | | 0.394 | 0.747 | CIRCULAR wrt β⁻/γ⁻ by construction; anti-aligned |
| zo1_A1 | −0.416 (−0.407) | | 0.379 | 0.747 | anti-aligned |

Paired (filtered, Holm): knn − scLDM_s0 = **+0.066 [+0.052, +0.077]**; A3_sel − scLDM_s0 =
**−0.075 [−0.101, −0.057]**; A3_sel − knn = −0.140; every method − transfer ≤ −0.28 (all p < 1e-4
except prior/scLDM-seed variation). Read-out: relative to plain transfer, scLDM/kNN/A3 do sit
significantly above (transfer is strongly *anti*-aligned, −0.34), but no predictor gets anywhere near
the +0.60 that the ground-truth half-B effect achieves — i.e. **nobody recovers γ**, in this
calibrated regime (all predictors had access to HepG2's other 968 training perturbations) as much as
in the paper's zero-shot regime. Donor-tracking methods (A1/A2/transfer, tvf 0.28–0.81) are the most
anti-aligned; the operator's error is structured against γ, not random w.r.t. it.

By DEG bin (`figures/gamma_alignment_by_deg_bin_*.png`, bins n≈28–67/pert-bin): interaction tracking
is **strength-dependent** — all three focal methods rise from ≈0/negative in the 5–19 bin to
+0.38…+0.44 in the 500+ bin (kNN 0.06→0.44 filtered); kNN leads in the weak/mid bins, the three are
within ~0.06 of each other at 500+. The operator's benchmark wins (task 1) therefore do **not** come
from γ recovery.

## (ii) Does scLDM track the template better but γ worse? — **Yes, and the pattern extends to the operator.**

Template-strength tracking corr(τ, τ̂) across perturbations: ceiling 0.975 > **A3 0.865 ≥ scLDM_s0
0.850** (s1/s2 0.845–0.852) > A2 0.76 > transfer/A1 0.747 > **kNN 0.677**. This replicates the frozen
report's shared-response strength ordering exactly (frozen `shared_strength_corr`: scLDM_s0 0.764 vs
kNN 0.664) and extends it: the Zo-1 operator tracks the HepG2 template slightly *better* than scLDM.
On γ it is the opposite ordering (scLDM −0.006 vs kNN +0.059, paired +0.066 favouring kNN; A3 −0.118).
Predicted-second-moment share in the template direction (tvf_hat): generic 1.00 ≫ A2 0.79–0.81 ≈
kNN 0.78 ≫ scLDM 0.50–0.54 ≈ A3 0.46–0.49 ≫ transfer 0.28 ≫ ceiling 0.12 — kNN/A2 predictions are
the most template-dominated; the ceiling carries the least (real idiosyncratic signal). Conserved-β
alignment after template removal (cbr): A1 0.88 > transfer 0.80 > A2 0.73 > A3 0.52 > scLDM 0.26 >
kNN 0.20 — the donor-analogue family lives in the conserved structure; scLDM/kNN put more of their
variance into HepG2-specific directions, which is where their sign-accuracy edge comes from, even
though those directions are mostly *not* γ either (pref tells that story: A3 0.557, scLDM 0.483 ≫
kNN 0.156 — kNN's magnitude shape is poor despite good per-DEG signs).

## (iii) Calibration-size curve — **score skill saturates fast; γ recovery never appears.**

`figures/calibration_curve_filtered.{png,pdf}`; tables `tables/calibration_{curve,summary,saturation}_filtered.csv`
(means over 5 nested subsets per n; gates: harness reproduces frozen kNN ≤9e-16 and task-1 operator finals
≤4e-14; reference lines rescored through the same code path, matching the frozen own-panel numbers exactly).

| n | knn full/spec/detect | op_a3 full/spec/detect | ridge full/spec/detect | op_a2 full/spec |
|---|---|---|---|---|
| 10 | 0.817 / 0.522 / 0.799 | 0.853 / 0.650 / 0.803 | 0.822 / 0.570 / 0.780 | 0.855 / 0.603 |
| 50 | 0.866 / 0.608 / 0.819 | 0.904 / 0.756 / 0.839 | 0.891 / 0.726 / 0.829 | 0.876 / 0.643 |
| 100 | 0.875 / 0.644 / 0.829 | 0.921 / 0.789 / 0.859 | 0.912 / 0.782 / 0.851 | 0.882 / 0.656 |
| 300 | 0.915 / 0.772 / 0.858 | **0.940 / 0.822 / 0.880** | 0.941 / 0.826 / 0.875 | 0.887 / 0.666 |
| 906 (all) | 0.936 / 0.821 / 0.878 | 0.951 / 0.850 / 0.895 | 0.955 / 0.850 / 0.888 | 0.887 / 0.667 |
| ref: scLDM_s0 | — | 0.933 / 0.767 / 0.841 | | |
| ref: transfer (n=0) | — | 0.821 / 0.659 / 0.743 | | |

* **Saturation (first n reaching ≥95% of the n=all value):** op_a3 full **n≈50**, detection **n≈100**;
  plain ridge full n≈100; op_a2 full/detection n≈10 (it plateaus immediately at a *lower* level);
  **specific does not saturate for anyone** (op_a3/ridge markers only at n=300; kNN's specific never
  reaches 95% before 906 and is still climbing). At n=300 the operator already matches or beats
  fully-trained scLDM on all three scores in the same convention (0.940>0.933, 0.822>0.767,
  0.880>0.841). This is broadly compatible with the paper's "~100–150 target perturbations"
  saturation *for the recoverable (template + conserved) structure* — but the paper's claim was about
  γ appearing at that scale, and:
* **γ⁻ alignment never improves with calibration size for any method:** op_a3 flat ≈ −0.10…−0.14 at
  every n (its diagnostics: gmr −0.103@10 … −0.108@906), op_a2 increasingly negative (−0.15→−0.30),
  ridge flat ≈ +0.02…+0.045, kNN slowly rising −0.005→+0.059. There is **no interaction-recovery
  phase transition anywhere between 10 and 906 perturbations**; the ~0.4 γ-tracking visible in the
  500+-DEG bin (§i) is a property of perturbation strength, not of calibration size.
* **Plain ridge ≈ the full operator** on every score at every n (≤0.007 apart at n=906; both 0.850
  specific), with slightly *better* γ alignment (+0.04 vs −0.11): on this benchmark the Zo-1 diagonal
  stage + rank truncation buy nothing measurable over a centred ridge transport of the donor analogue —
  what matters is the linear transport itself (and, per task 1, it dominates every non-transport
  baseline). The val-selected config (op_a3_sel: 0.953/0.838/0.899) sits on top of the defaults.
* Ceiling reference for orientation lives in the extended tables (shared-panel convention): the
  half-B GT effect rescored here would show full≈1.0 purely from label overlap (its cells are inside
  the truth DEGs) — excluded from the figure for that reason, kept in the CSV with a flag.

## (iv) Does anything contradict the AITHYRA claim? — **No; it reinforces it, with one nuance.**

The claim "zero-shot-style models recover the template and β but not γ" holds *a fortiori* here: our
predictors are not zero-shot (968 target-line perturbations available to every fitted method), yet
γ-alignment stays ≤ +0.07 while a half-sample GT reference reaches +0.60. Nuances worth stating:
(a) the paper's own quantitative anchors (638-set size, ‖T‖≈2.35, saturation at 100–150 target perts)
could not be verified from their released code/text (bioRxiv full text unreachable — see
`REFERENCE_AITHYRA.md`); our independent numbers are |P|=638 filtered (coincidence flagged), ‖T‖=3.22,
template energy 41.6% vs their verified 48.78% template variance; (b) γ recovery is perturbation-
strength dependent (≈0 weak, ≈0.4 strong) — a flat average hides that; (c) "not recovering γ" does
**not** mean "no useable signal": A3/scLDM beat transfer/kNN-family baselines on template-removed
shape correlation (pref) and on all three benchmark scores (task 1), i.e. they capture HepG2-specific
structure that is consistent across perturbations without capturing the line×perturbation interaction
of the held-out perturbation itself. Null results stated plainly: **no method beats the noise floor on
γ⁻; the calibration question may therefore be moot for γ — see (iii) for what actually varies with n.**
