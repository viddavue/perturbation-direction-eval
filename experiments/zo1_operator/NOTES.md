# NOTES.md — Zo-1-style operator vs scLDM / kNN / transfer on the HepG2 held-out benchmark

Written 2026-12-06, before any operator result was inspected (file mtime + git history are the proof).
Everything below was read from the repo / fetched artefacts; nothing is guessed. Where the task spec and
the repo disagree, the repo wins for evaluation and the spec wins for the operator — discrepancies are
listed in §5.

## 0. Where things actually live (repo discrepancy, flagged up front)

* The session workspace `/home/david/PycharmProjects/zo1` is the **Zo-1 paper release**
  (`code/zo1/operator.py` *is* Eqs. 7–9; `weights/replogle_nadig/<line>/` are the released operators).
  It contains **no** benchmark pipeline.
* The benchmark ("scLDM versus direct baselines") is
  `/home/david/PycharmProjects/perturbation-direction-eval` (local HEAD `da2b73d`; the frozen tables
  were generated from `108a8c6` on student03; the server checkout is `61c6afd`). Only commit touching
  evaluation/baselines since: `049a01a` (package restructure). Gate 3 (§6) proves the local checkout
  still reproduces the server's per-knockdown scores exactly, so this drift is immaterial.
* **Decision:** all new code lives in `perturbation-direction-eval/experiments/zo1_operator/` so the
  pipeline imports (`experiments.perturbation_direction.*`) work unchanged. Fetched data sits in its
  `data/` subdir, excluded via `.git/info/exclude` (no tracked file modified). Nothing in existing
  code/results was touched.
* Data pulled read-only from **student10** (ssh/rsync, port 5792; the earlier student04 pointer shows
  the same shared `/system/user` tree): prepared eval dirs `baselines_<v>`, `truth_<v>{,_val,_test}`,
  `eval_<v>` for v ∈ {filtered, all}. Byte sizes identical to remote; sha256 spot-checks matched.

## 1. Ground truth and data loading — how δ(c,p) is computed

`evaluation/ground_truth.py` (config: `experiments/configs/perturbation_direction/replogle_raw_eval.yaml`,
runner `runners/run_replogle_raw_eval.sh`, out dir on the server
`/system/user/studentwork/fleischa/replogle_raw_prepared/eval`):

* Raw **integer counts** are streamed from the prepared h5ads (`load_cells` rejects non-integer values);
  genes restricted and ordered to `metadata/replogle_train.json["genes"]` — the 2,000 model HVGs.
* Perturbed cells: `cell_line=hepg2` from the **test** file; controls: `non-targeting` cells from the
  **train** file (the test file has no HepG2 controls). Both are concatenated, then normalised:
  `sc.pp.normalize_total(target_sum=1e4)` + `log1p` — i.e. **CP10k recomputed within the 2,000-gene
  subset**, not CP10k of the whole cell (documented trap in REPORT_CHAPTER_NOTES.md).
* **δ(p) = mean log1p(CP10k) perturbed − mean log1p(CP10k) control** (group means via sparse indicator
  matmul, `group_means`). A perturbation is kept with ≥ 2×`min_cells` = 30 cells (config min_cells=15).
* DEGs: Scanpy Wilcoxon rank-sum (tie-corrected) vs control → BH `padj < α=0.05` **and** `|δ| > 0.1`.
* Split-half ceiling: seed 0, per-perturbation random halves A/B; effects+DEGs from half A, scored on
  half B's means (`ceiling.csv`); `padj_half_a` labels the changed/unchanged report's ceiling genes.
* Two data versions exist end-to-end: `filtered` (STATE's cell-load knockdown filter reproduced from raw
  counts, `data/knockdown_filter.py`, applied at prep time; primary) and `all` (every cell; robustness).
  The raw rebuild reproduces the frozen STATE-based files: gates A1–A4 (cells/counts/split) at the data
  stage and A5 (truth equality, tol 1e-9) at the eval stage.

**Effect caches** (`baselines/baselines.py`, what the operator consumes): per context,
`effects_<ctx>.parquet` = pert × gene matrix of the same δ convention, computed from the **train file
only**, one context at a time, keeping perturbations with ≥ `min_cells`=20 cells and subtracting that
context's non-targeting control mean. For HepG2 this covers exactly the 968 training perturbations
(`filtered`); val/test perturbations appear only via the truth dirs (`delta_true.parquet`, 60/312 rows).

## 2. What "transfer" and "kNN" do (exact definitions)

* **transfer** (`baselines.py`): stack the donor-context effect frames (contexts ≠ hepg2 →
  k562, rpe1, jurkat) reindexed to the 372 held-out perturbations; per perturbation take the mean over
  contexts **skipping NaN** (`groupby(level=1).mean()`). So it is the uniform mean of δ(c′,p) over the
  donors where p was measured — *bit-identical by construction to the operator's x(p)* (Gates 1/2 below).
  It uses **no HepG2 response at all**. Here: no perturbation lacked transfer support
  (`perturbations_without_transfer: []`); donor counts per test pert: mean 2.44, min 1, max 3.
* **generic**: one shared vector — the mean effect over HepG2 **training** perturbations
  (`generic_source: target_context_train`, 968 perts, none of them val/test) — tiled to all perturbations.
  Doubles as `--specific-ref`, i.e. the shared response **g** of the perturbation-specific report.
* **kNN** (`baselines/transfer_models.py::knn_transfer`): embedding of a perturbation = its donor
  effects with missing contexts filled by the row mean → mean over the 3 donors (= again x(p));
  similarity = Pearson correlation between query and candidate embeddings; candidates = HepG2
  **training** perturbations only (`effects_hepg2` index minus the 372 held-out ones; after dropping
  perturbations with no donor measurement anywhere: **n_train = 906**, filtered — the operator's fit-set
  criterion "≥1 donor measurement" gives the same 906, an independent cross-check); prediction =
  correlation-weighted mean of the k nearest candidates' HepG2 effects (negative similarities get weight
  0, weights renormalised; all-negative → plain mean); k ∈ {5,10,20,50} chosen by 5-fold-CV MSE
  (seed 0) among the training perturbations — **k=20** was chosen (filtered). Test perturbations never
  enter fitting; a leakage guard excludes any test pert with target-context training cells (none:
  `test_perts_with_target_train_cells: []`).
* **MLP / prior** (`learned_baselines.py`): trained P(up)−0.5 direction classifiers (SVD gene/pert
  embeddings; perturbations described by other-line effects only); direction-only → not scored in the
  changed-vs-unchanged report.
* **scLDM rows**: frozen w2+EMA generations (64 cells, seeds 0–2, paired noise z), effect = generated
  perturbed − generated control (both from the model). Reused from saved scores; **never regenerated**.

## 3. The three scores, the shared panel, the DEG bins

`evaluation/evaluate.py` + `metrics.py`, per method and report:

1. **Full effect** (`per_perturbation/`, headline `balanced_acc`): scored genes = true DEGs (Wilcoxon
   BH<0.05 ∧ |δ|>0.1, **target gene excluded** via `--exclude-target`) with δ≠0; called = |δ̂| > eps(=0);
   `balanced_acc` = mean recall on up-/down-DEGs (NaN unless both classes contribute). Summary = median
   over perturbations with ≥ `--min-degs` 5 scored DEGs.
2. **Perturbation-specific** (`per_perturbation_specific/`, headline `balanced_acc`): residual
   r = δ − β·g with β fitted per perturbation (OLS through the origin) against g = mean(generic)
   (`metrics.remove_shared`); specific DEGs = DEG ∧ |r| > 0.1; same sign machinery on r.
   `generic` itself is dropped here (its residual is ~0 by construction).
3. **Changed vs unchanged** (`per_perturbation_unchanged/`, headline `detect_auroc`): per perturbation,
   AUROC of |δ̂| separating changed genes (DEG ∧ scored ∧ δ≠0) from clearly unchanged genes
   (¬DEG ∧ |δ| < 0.05 ∧ padj ≥ 0.5; grey zone excluded). Panel adds ≥ `--min-unchanged` 20 unchanged genes.

**Shared panel** (`side_by_side.py`): per report, perturbations qualifying in **both** versions —
n_deg ≥ 5 in filtered ∩ all (DEG counts read from the per-perturbation tables of non-ceiling methods,
a truth property; unchanged report additionally n_unchanged ≥ 20 in both). Published sizes: full 191
(own 193/194), specific 190, unchanged 191. Committed membership:
`results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side_panel.csv` — `make_tables.py`
asserts the rebuilt panel equals it exactly (Gate 4).

**Statistics** (`stats.py`, conventions identical to the frozen tables): median over perturbations;
95% **percentile bootstrap** CI, 2,000 resamples, seed 0 (`default_rng(0)` fresh per call → reproducible
across methods); **two-sided Wilcoxon signed-rank** on paired per-perturbation differences; **Holm**
within each (report × version) family (reference `scLDM_s0`). Wide-table columns:
`status, n, median, ci_low, ci_high, n_paired, diff, diff_ci_low, diff_ci_high, p_raw, p_holm,
n_own, median_own, ci_low_own, ci_high_own` per version; md rendering via `side_by_side.markdown()`.

**DEG-count bins**: `evaluate.py` `STRENGTH_BINS = [5,20,100,500,∞]` → labels **5-19 / 20-99 / 100-499 /
500+** (same bins as `replogle_val60.json["binning"]` and the `by_strength*.csv` tables); x = the truth's
scored DEG count (target excluded), deliberately shared by all methods including the ceiling. The repo
has no artefact literally numbered "Figure 1/2"; the closest implemented styles are `plot_by_strength`
(metric vs these bins, house style) and `visualization/strength_gap.py` (paired gaps, log-spaced edges —
different question). `make_figures.py` clones `plot_by_strength`'s drawing for all three reports, incl.
the unchanged report that evaluate.py does not plot.

## 4. Where the saved per-knockdown scores live (reused, not re-run)

* Server (mirrored locally into `data/eval_<v>/`, 43 files each): `summary{,_specific,_unchanged}.csv`,
  `by_strength*.csv`, `methods.json`, `per_perturbation{,_specific,_unchanged}/<method>.csv` for methods
  `scLDM_s0..s2` (+`(shuffled)` variants), `knn`, `mlp`, `generic`, `transfer`, `prior`,
  `noise_ceiling_(split-half)`.
* Committed frozen tables (the source of the cited 0.934/0.770/0.845 etc.):
  `results/replogle_raw_hvg2000/replogle_raw_test312_w2ema_3seeds_side_by_side*.{md,csv}` (+ `_panel.csv`,
  provenance JSON with input hashes).
* Prediction matrices for reference methods: `data/baselines_<v>/delta_{knn,transfer,generic}.parquet`
  (pert × gene, float64) — used by Gate 3 and reusable downstream.
* Raw merged long-form copy of every per-knockdown metric: `results/per_knockdown_scores_merged.csv`
  (written by `make_tables.py`).

## 5. Spec ↔ repo / release discrepancies (deliberate choices)

1. **Fit set.** The released zo1 operator (`fit_and_save`) refits on **train+val** of the held-out line
   to predict test. The task spec and benchmark hygiene require **train-only** fitting with val used
   exclusively for hyperparameter selection. Followed the spec: fitting set = HepG2 train perts with
   ≥1 donor (906 filtered / 1478 all); val/test HepG2 responses never enter any fit (asserted in
   `build_inputs.py`: `effects_hepg2 ∩ (val ∪ test) = ∅`, mirroring the kNN baseline's own guard).
2. **Donor eligibility semantics.** The released `Conds.donors` applies the same `allowed` mask to donor
   rows as to fit eligibility (their val/test condition rows can therefore lose donor support). In this
   benchmark every donor measurement lives in the train-file effect caches, so split labelling cannot
   leak: donor eligibility is automatic. My builder does not apply split masks to donor rows.
3. **"transfer" vs A1.** The repo's transfer baseline predicts x(p) itself; the spec's A1 predicts
   Ȳ + (x − X̄) — the same donor analogue affinely recalibrated onto the fitting-set means (slope fixed
   to 1). A0 (= saved transfer scores) and A1 therefore differ by that calibration; both are reported.
4. **x(p) definition.** Spec "uniform mean over donors where p was measured" = repo transfer's
   NaN-skipping context mean = kNN's filled-mean embedding. Verified bit-level (Gate 1: max |diff|
   2.2e-16 filtered / 4.4e-16 all vs the saved `delta_transfer.parquet`).
5. **Cell-count thresholds.** Truth keeps ≥30 cells/perturbation (min_cells 15 × 2 halves); effect
   caches keep ≥20 (baselines.min_cells). Unchanged from the frozen pipeline — the operator inherits
   exactly the matrices transfer/kNN were built from.
6. **Paper defaults.** mu=0.1, λ=10, r=128 coincide with the released code's defaults
   (`fit(lam=10.0, rank=128, mu=0.1)`); numerical equivalence of my module to the released operator is
   unit-tested (`test_zo1op.py::test_matches_released_zo1_operator`, incl. the yb fallback path).
7. **Solve form.** Spec allows the dual/Woodbury form when n_fit < n_genes (906 < 2000 here): used by
   default, tested equal to the primal solve (rtol 1e-8) at n<g, n=g, n>g.

## 6. Hygiene gates (what was checked, where the receipts are)

| gate | what it proves | receipt |
|---|---|---|
| 1 `build_inputs` | reconstructed donor analogues ≡ saved transfer baseline (max abs diff ≤ 5e-16) | `data/inputs_<v>.manifest.json` |
| 2 `build_inputs` | fit-set size ≡ kNN baseline's own n_train (906 / 1478) | same manifest |
| 3 `score_all gate_filtered_test` | local `evaluate.py` reproduces the server's per-knockdown scores for knn/transfer/generic/ceiling (≤1e-12, NaN patterns identical) — local code ≡ frozen code | `logs/gate_result.json` |
| 4 `make_tables` | rebuilt shared panel ≡ committed panel CSV; every pre-existing table row reproduces exactly (all stats except `p_holm`, which legitimately moves when the Holm family grows with the new rows — reported, not hidden) | `results/tables_gates.json` |
| unit tests | A1 reduction, exact recovery of a known A (orthonormal design), dual≡primal, rank-truncation subspace, yb fallback, shape guards, ≡ released zo1 operator | `test_zo1op.py` (12 passed) |

Leakage audit: the fitting code path receives only `X_fit` (donor-cache means) and `Y_fit`
(`effects_hepg2` restricted to train perts); selection reads only `evalsel_*` validation summaries under
the pre-registered rule (`config/selection_rule.md`, written before any scoring ran); all scoring/stats
functions are imported from the repo unmodified. Seeds: 0 everywhere (bootstrap, derangement, CV folds,
subsets). Fallback accounting (spec requirement): **val 0, test 0 perturbations without donor support in
either version** — the yb fallback never fires on a scored panel; it only removed 62 (filtered) / 1 (all)
*fitting* candidates that lack any donor measurement. Should that change, the counts are in
`data/inputs_<v>.manifest.json` and per-config params JSONs.

**Gate outcomes.** Gate 3: 9 tables compared (knn/transfer/generic × three reports + ceiling), max abs
diff **7.22e-15** — bit-exact for full/unchanged reports and the ceiling; the specific report shows
float re-association in the per-perturbation β fit only. PASS ⇒ local code ≡ frozen server code.
Gate 4: rebuilt shared panels identical to the committed panel CSV (191/190/191); every pre-existing
table row reproduces exactly on n, median, CI, paired diff/CI and p_raw; only `p_holm` moves, because
the Holm family grows with the new zo1 rows (documented in the extended tables' header). Val-selection
detail: four configs land within 0.002 on the val specific endpoint (best 0.8522, default 0.8517,
chosen μ=1/r=32 at 0.8506, tie-broken by detection AUROC); test conclusions are insensitive to this
choice (default vs selected differ by ≤0.011 on every report).

## 7. Environment & provenance

Python 3.11 (`/home/david/anaconda3/envs/scldm/bin/python`): numpy 1.26.4, pandas 2.3.3, scipy 1.17.1,
scikit-learn 1.9.0, pyarrow 25.0.1, anndata 0.12.19, h5py 3.16.0, matplotlib 3.11.1 (Agg). CPU only.
Repo commits: local `da2b73d` (+ this untracked experiment dir), tables source `108a8c6`, server
checkout `61c6afd`. Machine-readable record: `provenance.json` (git state, library versions, sha256 of
every input/output that matters, resolved configs, timestamps) — written by `record_provenance.py`.

## 8. File map (this directory)

```
zo1op.py                 operator (Eqs. 7-9) + ladder A1/A2/A3   test_zo1op.py   unit tests (pytest)
build_inputs.py          effect caches + split -> X/Y (+ gates)  fit_predict.py  ladder/grid predictions
score_all.py             evaluate.py driver: gate -> val grid -> select -> test eval
select (inside score_all) pre-registered val selection           config/selection_rule.md  the rule
make_tables.py           extended Table 2/3 + win fractions + merged scores (repo stats/side_by_side)
make_figures.py          DEG-bin figures (house style clone)     record_provenance.py  provenance.json
data/                    fetched artefacts (git-excluded)        predictions/<v>/{val,test,final,params}/
eval_gate_filtered/      gate-3 rescoring                        evalsel_<v>/         val grid scores
eval_zo1_<v>/            final test scores                       selection/           selection records
results/{tables,figures}/ deliverables                           RESULTS.md           verdict
NOTES.md  README.md  provenance.json  logs/                      fit_predict.log  rsync.log
```
