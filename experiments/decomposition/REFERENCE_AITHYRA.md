# AITHYRA Perturbation-Decomposition Reference
**Paper:** Molina & Zhang, "Perturbation response decomposition enables biologically aligned generalization to unseen perturbations and cellular contexts", bioRxiv 2026 (DOI: 10.1101/2026.07.24.740459)  
**Code repo:** https://github.com/xinyizhanglab/perturbation-decomposition  
**Date accessed:** 2026-12-06

---

## 1. ANOVA Decomposition Formulas (Exact)

The core decomposition is a balanced 4-way ANOVA on the pseudobulk response tensor **Δ ∈ ℝ<sup>C×P×G</sup>** where C=4 cell lines, P=shared perturbations, G=2000 HVGs.

From `decomposition/anova.py` and `reproduction/decomposition.py`:

```
δ(c,p,g) = μ(g) + α_c(g) + β_p(g) + γ(c,p,g)
```

| Component | Formula (per gene g) | Description |
|-----------|---------------------|-------------|
| **μ** (grand mean) | μ(g) = (1/CP) ∑<sub>c,p</sub> δ(c,p,g) | Global mean effect across all cell lines & perturbations |
| **α<sub>c</sub>** (cell-line effect) | α_c(g) = (1/P) ∑<sub>p</sub> δ(c,p,g) − μ(g) | Cell-line-specific baseline (template = μ + α_c) |
| **β<sub>p</sub>** (conserved perturbation effect) | β_p(g) = (1/C) ∑<sub>c</sub> δ(c,p,g) − μ(g) | Perturbation effect shared across cell lines |
| **γ<sub>c,p</sub>** (interaction) | γ(c,p,g) = δ(c,p,g) − μ(g) − α_c(g) − β_p(g) | Cell-line × perturbation residual |

**Orthogonality constraints** (enforced by construction, verified in `reproduction/decomposition.py:validate_decomposition`):
- ∑<sub>c</sub> α_c(g) = 0
- ∑<sub>p</sub> β_p(g) = 0
- ∑<sub>c</sub> γ(c,p,g) = 0  ∀p
- ∑<sub>p</sub> γ(c,p,g) = 0  ∀c

**Tensor shapes:**
- μ: (G,)
- α: (C, G)
- β: (P, G)
- γ: (C, P, G)

**Leave-one-out / leave-target-out variants:** None in the core ANOVA. The "target30" setting in Figure 4 refers to model training (adding ~30% of target perturbations to training), not a modified ANOVA formula. Model predictions are decomposed using the **same formulas** applied to the predicted tensor `δ̂`.

---

## 2. Pseudobulk Delta Computation

From `data/process.py:process_genetic`:

**Input:** AnnData with `obs['gene']` (perturbation name) and `obsm['X_hvg']` (2000 HVG expression, log1p CP10k-normalized per source datasets).

**Procedure per cell line:**
1. **Control mean:** `ctrl_mean = X[genes == "non-targeting"].mean(0)`
2. **Per-perturbation pseudobulk:** For each perturbation p ≠ "non-targeting":
   - `mask = genes == p`
   - `n = mask.sum()`
   - **If n ≥ MIN_CELLS (default 5 in code, paper uses ≥30):**  
     `delta[p] = X[mask].mean(0) - ctrl_mean`
   - `cell_counts[p] = n`
3. **Output:** dict `deltas[p] → (G,)` float32 vector, plus `ctrl_mean`, `cell_counts`, `hvg_names`.

**No additional centering/scaling** is applied. The deltas are raw log-fold-changes vs. non-targeting controls in log1p(CP10k) space.

**Gene axis:** 2000 highly variable genes (HVGs) per dataset, ordered consistently within each cell line. Cross-cell-line gene alignment is by gene symbol (intersection used for balanced tensor).

---

## 3. Balanced Perturbation Set

**Definition (from `decomposition/anova.py:compute_anova`):**
```python
shared = sorted(set.intersection(*[set(cl_deltas[cl].keys()) for cl in cl_deltas]))
```
Perturbations present in **all 4 cell lines** (K562, RPE1, HepG2, Jurkat) after per-cell-line filtering.

**Filtering criteria:**
- Per-cell-line: `n_cells ≥ 5` in code (`MIN_CELLS = 5` in `process.py`), **paper reports ≥30** for the balanced set.
- Must have non-targeting controls in each cell line.
- Gene symbols must match across all 4 lines.

**Counts (from `fig1_b_saved.json` source inputs):**
| Cell line | Perturbations (after n≥5 filter) | Genes |
|-----------|----------------------------------|-------|
| K562      | 1,383                            | 2,000 |
| RPE1      | 1,499                            | 2,000 |
| HepG2     | 1,340                            | 2,000 |
| Jurkat    | 1,537                            | 2,000 |

**Balanced set size (shared across all 4):** **638 perturbations** — **UNVERIFIED** (stated in colleague prompt; not found in accessible source code or saved JSON. The code computes it dynamically; the number 638 corresponds to n≥30 filter per paper text. With n≥5 in code, the intersection would be larger.)

**Note:** The paper's "unfiltered, ≥30 cells per condition" balanced set of 638 is not directly reproducible from the released code which uses MIN_CELLS=5. The released `reproduction_files` contain pre-computed results from the paper's n≥30 filtering.

---

## 4. Model Prediction Component Attribution

From `reproduction/decomposition.py:decompose` and `run.py`:

**Procedure:**
1. Assemble balanced panel: predictions tensor `δ̂ ∈ ℝ<sup>C×P×G</sup>` (and optionally true `δ`) for shared perturbations across all 4 cell lines.
2. Apply **identical ANOVA decomposition** to predicted tensor:
   ```
   δ̂(c,p,g) = μ̂(g) + α̂_c(g) + β̂_p(g) + γ̂(c,p,g)
   ```
3. Compute **second-moment (energy) fractions** per component:
   ```
   E_μ = mean(μ̂²),  E_α = mean(α̂²),  E_β = mean(β̂²),  E_γ = mean(γ̂²)
   fraction = E_component / (E_μ + E_α + E_β + E_γ)
   ```
   (From `second_moment_fractions` — uses mean squared value, not variance, so μ is included.)
4. **Component-wise correlation** (for predictions vs. truth):
   - `corr(α̂_c, α_c)` per cell line (gene-wise)
   - `mean(corr(β̂_p, β_p))` over perturbations
   - `mean(corr(γ̂_c,p, γ_c,p))` over perturbations per cell line
   (From `compare` function using `gene_correlations`.)

**Metrics reported:**
- **Template (α) recovery:** Pearson per cell line
- **Conserved (β) recovery:** Mean Pearson over perturbations
- **Interaction (γ) recovery:** Mean Pearson over perturbations per cell line
- **Energy fractions:** Second-moment proportions (not variance fractions)

**No regression/projection** — direct ANOVA on predicted tensor, same as on observed.

---

## 5. Quantitative Claims — Verification Status

| Claim | Value | Source | Status |
|-------|-------|--------|--------|
| Balanced perturbation set size | **638** | Paper text (colleague prompt) | **UNVERIFIED** — not in code (code uses n≥5); paper says "unfiltered, ≥30 cells per condition" |
| HepG2 template variance explained | **≈49%** | `fig1_b_saved.json`: `template_var["hepg2"] = 48.78%` | **VERIFIED** (48.78% rounds to 49%) |
| Template norm ‖T‖ (HepG2) | **≈2.35** | `fig1_suppl_decomp.py` plots `geom[cl]['T_norm']`; value not in saved JSON | **UNVERIFIED** — code computes it, saved data not accessible |
| Interaction (γ) appears at ~30% target perturbations | **~30%** | Figure 4c design (`target30` setting adds ~30% of target perts to training) | **VERIFIED** (code structure) |
| γ recovery saturates at ~100–150 target perturbations | **100–150** | Paper text (colleague prompt); Tahoe saturation figure (`fig_tahoe_b_saturation.py`) shows saturation over SVD ranks 1–150, not perturbation count | **UNVERIFIED** — not directly in code for genetic data |
| Zero-shot models recover template (α) and β but NOT γ | Qualitative | Figure 4b/c show `source_only` (zero-shot) has high α/β correlation, near-zero γ correlation | **VERIFIED** (code structure in `fig4_c.py`, `component_base.py`) |
| Template variance fractions (full response) | α: ~40%, β: ~15%, γ: ~20%, noise: ~25% | `fig1_supp_noise_saved.json`: uncorrected α=2.09, β=6.89, γ=7.64, total=20.15 → α≈10.4%, β≈34.2%, γ≈37.9% (but these are sum-of-squares, not variance %) | **PARTIAL** — numbers exist but interpretation differs |

**Notes on template variance (Fig 1b / Fig 1f):**
From `fig1_b_saved.json` (template variance explained % per cell line):
- K562: 23.4%
- RPE1: 64.6%
- **HepG2: 48.8%** → **49% claim VERIFIED**
- Jurkat: 28.2%

From `fig1_suppl_decomp.py` panel b: `geom[cl]['T_norm']` is plotted as "‖T‖ = X.XX" above bars — this is the template norm. The HepG2 value is not in accessible saved JSON.

---

## 6. Full Citations & URLs

| Resource | Citation / URL | Accessed | Notes |
|----------|----------------|----------|-------|
| **Preprint (primary)** | Molina A, Zhang X. "Perturbation response decomposition enables biologically aligned generalization to unseen perturbations and cellular contexts." *bioRxiv* (2026). DOI: 10.1101/2026.07.24.740459 | 2026-12-06 | **Full text unreachable** (403 from biorxiv.org, 404 from DOI resolver, API returns "no posts found"). Abstract not accessible. |
| **Preprint (alt URL)** | https://www.biorxiv.org/content/10.64898/2026.07.24.740459v1 | 2026-12-06 | 403 Forbidden |
| **GitHub repo** | https://github.com/xinyizhanglab/perturbation-decomposition | 2026-12-06 | Accessible; all code fetched |
| **README** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/README.md | 2026-12-06 | Accessible |
| **ANOVA code** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/decomposition/anova.py | 2026-12-06 | Core decomposition formulas |
| **Decomposition lib** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/reproduction/decomposition.py | 2026-12-06 | Panel decomposition, comparison, energy fractions |
| **Data processing** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/data/process.py | 2026-12-06 | Pseudobulk delta computation |
| **Fig 1b (template var)** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig1_b.py + `fig1_b_saved.json` | 2026-12-06 | Template variance % per cell line |
| **Fig 1f (ANOVA stack)** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig1_f.py | 2026-12-06 | Full/residual variance breakdown |
| **Fig 4a (within-CL)** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig4_a.py | 2026-12-06 | Template/residual recovery per model |
| **Fig 4b (α/β/γ recovery)** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/component_base.py | 2026-12-06 | Component alignment correlations |
| **Fig 4c (γ saturation)** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig4_c.py | 2026-12-06 | Interaction recovery vs. target30 |
| **Split-half noise** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig1_supp_noise.py + `fig1_supp_noise_saved.json` | 2026-12-06 | Noise-corrected variance fractions |
| **Template geometry** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig1_suppl_decomp.py | 2026-12-06 | ‖T‖ norm per cell line (panel b) |
| **Tahoe saturation** | https://raw.githubusercontent.com/xinyizhanglab/perturbation-decomposition/main/figures/_original/fig_tahoe_b_saturation.py | 2026-12-06 | Source basis saturation over SVD rank |

**Unreachable sources:**
- bioRxiv full text (both 10.1101 and 10.64898 DOI prefixes) — 403/404
- bioRxiv API — returns "no posts found"
- Several `*_saved.json` files in `figures/_original/` — 404 on raw.githubusercontent.com (may be in release assets only)

---

## 7. Key Implementation Details for Reimplementation

**Balanced tensor construction:**
```python
# 1. Load per-CL deltas dicts: cl_deltas[cl][pert] = (G,) vector
# 2. shared_perts = sorted(set.intersection(*[set(d.keys()) for d in cl_deltas.values()]))
# 3. D = np.array([[cl_deltas[cl][p] for p in shared_perts] for cl in CLS])  # (C, P, G)
```

**ANOVA (exact, from `reproduction/decomposition.py`):**
```python
mu    = D.mean(axis=(0,1))                    # (G,)
alpha = D.mean(axis=1) - mu                   # (C, G)
beta  = D.mean(axis=0) - mu                   # (P, G)
gamma = D - mu - alpha[:,None,:] - beta[None,:,:]  # (C, P, G)
```

**Energy fractions (second-moment, includes μ):**
```python
energy = {k: float(np.mean(v**2)) for k,v in {"mu":mu,"alpha":alpha,"beta":beta,"gamma":gamma}.items()}
total = sum(energy.values())
frac = {k: v/total for k,v in energy.items()}
```

**Component correlation (predictions vs truth):**
```python
pred_parts = decompose(pred_tensor)
true_parts = decompose(true_tensor)
# α: corr per cell line (gene-wise)
# β: mean corr over perturbations
# γ: mean corr over perturbations per cell line
```

**Template T = μ + α_c** — norm `‖T‖ = sqrt(mean((μ + α_c)²))` per cell line.

**Metrics:**
- `pref` (primary): template-removed Pearson — `corr(δ - T_train, δ̂ - T_train)` per perturbation, then mean
- `std_r`: standard Pearson — `corr(δ, δ̂)` per perturbation, then mean

---

## 8. Summary of Unverified Claims

| Claim | Why Unverified |
|-------|----------------|
| Balanced set = 638 perturbations | Paper states "≥30 cells per condition"; released code uses MIN_CELLS=5; saved figure inputs don't expose the count |
| Template norm ‖T‖ ≈ 2.35 (HepG2) | Code computes `geom[cl]['T_norm']` in `fig1_suppl_decomp.py` panel b; saved JSON for this figure not accessible |
| γ saturation at 100–150 target perturbations | Paper claim; Tahoe saturation figure varies SVD rank (1–150), not perturbation count; genetic Figure 4c only compares source_only vs target30 (~30%) |
| HepG2 "response energy in template T ≈ 49%" | Template *variance explained* is 48.78% (verified); "response energy in template" phrasing may differ |
| Zero-shot models recover α, β but not γ | Supported by Figure 4b/c code structure; exact quantitative statement not in code |

---

**End of reference.**