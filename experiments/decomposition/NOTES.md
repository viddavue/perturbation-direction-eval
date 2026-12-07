# NOTES.md — response-component decomposition & calibration-size experiment

Companion to `../zo1_operator/NOTES.md` (which documents the benchmark pipeline in full; §-references
below point there unless stated). Written 2026-12-06 before any decomposition result was inspected.

## 0. What this experiment is and what it reuses

Question: decompose every method's predicted HepG2 effect vectors into AITHYRA-style response
components (template / conserved-β / interaction-γ) and measure how many HepG2 **training**
perturbations ("calibration size") kNN and the Zo-1 operator need before they recover the
line×perturbation interaction γ — where does fully-trained scLDM sit on that curve?

Reuse (no reimplementation, no modification of existing code/results):
* operator module `../zo1_operator/zo1op.py` (+ its unit-tested equivalence to the released Zo-1 code),
  its fitting matrices `../zo1_operator/data/inputs_<v>.npz`, its final predictions
  `../zo1_operator/predictions/<v>/final/*.parquet`, its selection records;
* repo evaluation: `experiments.perturbation_direction.baselines.transfer_models.knn_transfer` (kNN),
  `evaluation.evaluate` CLI via `score_chunks` (the three scores), `evaluation.stats` (paired tests),
  `evaluation.metrics` conventions inherited through evaluate.py;
* fetched artefacts in `data/` (see §4): MLP/prior effect matrices, scLDM seed-0/1/2 generation
  profiles (with sha256 manifest), plus everything already mirrored under `../zo1_operator/data/`
  (effect caches, truth dirs, frozen eval dirs).

## 1. NOTATION (deliberate, per the task spec)

* **τ** (tau) = *this project's* shared-response / template coefficient: τ_p = ⟨δ_p, T⟩/‖T‖² with the
  training-centroid template T_train. In the report draft, "β_p" sometimes meant this shared-response
  coefficient — never use β for it here.
* **β_p, γ(c,p)** keep the **AITHYRA** meanings: β_p = perturbation effect conserved across lines
  (perturbation means over the four lines, minus grand mean); γ(c,p) = line×perturbation interaction
  residual. Superscript **minus** (β⁻, γ⁻) = the leave-target-out variants defined in §3.
* `cgmr` column = corr(ε̂, γ⁻_HepG2) after projecting the training template out of the prediction —
  the informative interaction-alignment column; `corr_cg` = corr(δ̂, γ_HepG2) unprojected.

## 2. Ground-truth effects δ(c,p) and where everything lives (repo facts)

Per `../zo1_operator/NOTES.md` §1–§4 (unchanged here): δ = mean log1p(CP10k-within-the-2,000-gene-
subset) perturbed − mean log1p(CP10k) non-targeting control; HepG2 controls pooled from the train
file; truth kept at ≥30 cells/perturbation; DEGs = Wilcoxon BH<0.05 ∧ |δ|>0.1; three scores and the
shared panel exactly as in the frozen tables; DEG bins 5-19/20-99/100-499/500+.

Sources used here (all read-only copies or imports):
* donor-line and HepG2-training effect matrices: `../zo1_operator/data/baselines_<v>/effects_{ctx}.parquet`
  (train-file cells, ≥20 cells/perturbation, same δ convention via `baselines.py`'s reuse of
  `ground_truth.lognorm/group_means`);
* HepG2 held-out truth: `../zo1_operator/data/truth_<v>{,_val,_test}/delta_true.parquet` (372/60/312);
* frozen per-knockdown scores: `../zo1_operator/data/eval_<v>/`;
* **fetched for this experiment** (`data/`, manifest `data/FETCH_MANIFEST.json`):
  `delta_{mlp,prior}_{filtered,all}.parquet` (372×2000 float32 effect matrices from
  `learned_<v>/`) and `sclDM_pred_seed{0,1,2}.parquet` (313×2000 float64 **profiles including the
  non-targeting control row**; δ̂ = profile − control row, the exact transform evaluate.py applies).

## 3. Balanced tensor and components (`tensor.py`, unit-tested in `test_tensor.py`)

* Per-line δ covering every measured perturbation: donor lines from their effect caches; HepG2 =
  effects_hepg2 (train perts) ∪ delta_true (held-out perts) — asserted disjoint, gene order asserted.
* **Balanced set P** = perturbations measured in **all four lines**: |P| = **638** (filtered, primary),
  **1444** (unfiltered robustness). The paper's balanced-set number is also 638 — but their released
  code filters at MIN_CELLS=5 while the paper text says ≥30, and the subagent extraction could not
  verify 638 from accessible sources (`REFERENCE_AITHYRA.md` §3/§8); our caches carry ≥20 (donors) /
  ≥30 (truth) cells. The numeric coincidence is reported, **not** claimed as reproduction.
* Components exactly per the paper's ANOVA (`decomposition/anova.py` as extracted): μ = grand mean;
  α_c = line mean − μ; β_p = perturbation mean − μ; γ = residual. On the balanced design these are
  mutually orthogonal and sum to δ exactly — unit-tested synthetically **and** asserted on the real
  tensors (reconstruction and zero-marginal residuals ≤ ~2e-16 relative).
* **Leave-target-out variants** (spec §1.3; used ONLY post-hoc): T = mean_{p∈P} δ(HepG2,p);
  β⁻_p = donor-mean δ(c′,p) − donor grand mean; γ⁻_p = δ(HepG2,p) − T − β⁻_p. Rationale (spec): the
  paper's β_p averages over all four lines and therefore contains γ(hepg2,p)/4 + target noise.
* Sanity numbers (printed by `tensor.py`, stored in `tensor_<v>_sanity.json`): filtered ‖T‖ = 3.22,
  HepG2 response energy in the template direction = **41.6%** (all: 3.44 / 42.3%). Paper comparators:
  template *variance* 48.78% (VERIFIED from their saved figure JSON; a different statistic — we report
  projection energy), ‖T‖ ≈ 2.35 (UNVERIFIED). Deviations are consistent with preprocessing
  differences (raw rebuild + knockdown filter + 2,000-gene CP10k vs their STATE-file pipeline);
  flagged, not chased.
* Stored as `tensor_<v>.npz` (D float32, P, genes, T, β⁻, γ⁻, μ, α, β, γ).

## 4. Attribution protocol (`attribution.py`) and coverage

Per method (scLDM_s0..s2, knn, transfer, generic, mlp, prior, zo1_A1/A2_default/A2_selected/
A3_default/A3_selected, ceiling_halfB) and every test perturbation p ∈ **Q = P ∩ test312**
(**|Q| = 180 filtered / 255 all** — reported prominently; the spec's <60 fallback clause did not
trigger but is implemented): gene-wise Pearson quantities pref (template-removed, reference fixed to
T_train = centroid of the 968 HepG2 training responses), τ/τ̂, ε/ε̂, tvf (second-moment share along
T_train — AITHYRA's energy-fraction convention, includes the mean structure), alignments with
β, γ_HepG2, β⁻, γ⁻ and their `*_resid` versions (projecting T_train out of δ̂ yields exactly ε̂, so
`*_resid` ≡ corr(ε̂, ·)). Across-pert: corr(τ, τ̂), pooled corr(ε̂, ε). Paired statistics vs scLDM_s0
and kNN via repo `stats.paired_difference` (bootstrap CI, Wilcoxon, Holm within each
(quantity × comparator) family). DEG-binned γ⁻-alignment figure for scLDM_s0 / kNN / zo1_A3_selected.

**Circularity / degeneracy flags (kept in the tables' `flag` column, not interpreted):**
`transfer` is built from the same donor responses that define β⁻/γ⁻ (circular); `generic` is one
constant vector (alignments degenerate); `mlp`/`prior` output direction confidences, not effect sizes;
`ceiling_halfB` is a ground-truth-derived diagnostic (half-B effect), included because the spec asks
for the ceiling "if per-perturbation vectors exist" — they do (`delta_half_b.parquet`).

Leakage audit: attribution contains **no fitting code path**; tensor-derived quantities appear only
inside correlation computations whose outputs are reported post hoc. Nothing fitted or selected
anywhere in either experiment consumed a tensor quantity (predictors were built earlier, from caches).

## 5. Calibration-size curve (`calibration.py`) — protocol and deviations

* Pool: the 906 HepG2 **train** perturbations with ≥1 donor measurement (= `inputs_filtered.npz`
  fit_perts; identical to the kNN baseline's library). **Deviation, flagged:** the spec says "draw
  subsets from the HepG2 training perturbations"; drawing from all 968 would make the *effective* n
  differ per method (the 62 donor-less perts cannot enter any fit). The pool restriction makes n
  exact and comparable across methods; it removes only perts no method could ever use.
* Sizes n ∈ {10,25,50,100,150,300} × seeds 0–4 (**nested**: prefix of `default_rng(seed)` permutation
  of the pool) + n = all (906). Methods: kNN (repo `knn_transfer`, library = subset, internal 5-fold CV
  re-picks k among ks adapted to n ≥ 2k, seed 0), op_A2 (μ=0.1), op_A3 (μ=0.1, λ=10, **r = min(128,
  n−1)**, otherwise paper defaults), plain ridge (λ=10, centred, no diagonal stage, no truncation —
  control), and n=0 → plain transfer with no intercept (stated, per spec; fitted methods undefined).
  At n=all the validation-selected operator config (from `../zo1_operator/selection/`, chosen on the
  60 val perturbations only) is additionally reported as `op_a3_sel`. **No per-n retuning** beyond
  r = min(128, n−1) — stated per spec.
* Scores: canonical `evaluate.py` (same flags as the frozen pipeline), chunked ≤10 baselines per call
  (its plot palette caps at 12 entities; CSVs unaffected). Convention note: curve points live on
  evaluate.py's **own ≥5-DEG panel of the 312 test perturbations**, not the 191 shared panel; all
  horizontal reference lines (scLDM_s0 from its frozen profiles, half-B GT effect, transfer) are
  rescored through the same code path so lines and curves are comparable.
* Vector diagnostics per run: pref over all 312 (T_train fixed = full-training centroid, so curves are
  comparable across n); γ⁻ alignment (ε̂ vs γ⁻) over Q.
* Gates (`calibration_gates_<v>.json`): kNN at n=all must reproduce the frozen `delta_knn.parquet`
  (<1e-9); op_A2/op_A3 at n=all must reproduce the task-1 finals (`zo1_A2_default` /
  `zo1_A3_default` parquets, <1e-12). Failure aborts tabulation.
* Version scope: curves on **filtered (primary)** only; the attribution main table runs on both
  versions (robustness). Stated here and in RESULTS.md.
* Figure/reference conventions: horizontal reference lines (scLDM_s0, transfer) are rescored from the
  frozen prediction matrices through the same chunked evaluate.py path (they reproduce the frozen
  own-panel medians exactly). The half-B GT vector is **not** drawn as a score line: rescored as an
  ordinary baseline it is label-overlapping (full ≈ 1.0 because its cells define part of the truth
  DEGs); it is kept in the CSV with an explicit flag and used only for the γ-alignment diagnostic.

## 6. AITHYRA reference (extracted by a research subagent; full detail in `REFERENCE_AITHYRA.md`)

Formulas match §3 above (transcribed from their `decomposition/anova.py` /
`reproduction/decomposition.py`). Their attribution = the SAME ANOVA applied to the predicted tensor
+ second-moment energy fractions + component-wise correlations (mean-over-perturbations Pearson); no
regression/projection. Their pseudobulk: log1p CP10k, per-line non-targeting control mean subtracted,
MIN_CELLS=5 in code (paper text ≥30), 2,000 HVGs aligned by symbol — same conventions as this repo.
Claim status: template variance 48.78% VERIFIED (their saved fig JSON); "zero-shot recovers α/β but
not γ" supported by their Fig 4b/c code structure; 638 / ‖T‖≈2.35 / saturation-at-100–150 UNVERIFIED
from accessible sources; bioRxiv full text unreachable (403/404) — everything quantitative from the
paper body is marked accordingly in `REFERENCE_AITHYRA.md`. Our experiment differs from their zero-shot
setting deliberately: HepG2's other 968 perturbations ARE available to all predictors here (the
**calibrated regime**), which is the comparison the hypothesis needs.

## 7. Environment, seeds, provenance

Same env as `../zo1_operator` (conda `scldm`, Python 3.11; numpy 1.26.4, pandas 2.3.3, scipy 1.17.1,
scikit-learn 1.9.0, pyarrow 25.0.1, matplotlib 3.11.1 Agg), CPU only. Seeds: 0 (subsets 0–4; bootstrap
/Wilcoxon seed 0; kNN internal CV seed 0). Repo commit `da2b73d` (+ untracked experiment dirs).
Machine-readable record: `provenance.json` (written last by `record_provenance.py`), input hashes in
`data/FETCH_MANIFEST.json` and `tensor_<v>_sanity.json`, gate receipts in `tables/` and
`calibration_gates_filtered.json`. Run order: `tensor.py` → `attribution.py` → `calibration.py` →
`record_provenance.py`.
