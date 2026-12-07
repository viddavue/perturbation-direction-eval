# Replogle HepG2 test perturbations: Zo-1 operator ladder added to the raw-rebuild side-by-side (filtered | all)

Median balanced sign accuracy on the **shared panel**: perturbations with >= 5 scored DEGs (target gene excluded) in every version (filtered, all), per report. 95% percentile bootstrap CI over perturbations (2000 resamples, seed 0). Δ = paired median difference scLDM_s0 − method (> 0: scLDM_s0 better) with its bootstrap CI; p = two-sided Wilcoxon signed-rank, raw / Holm within each column (report × version). n = perturbations entering the median: at most the panel size, fewer where the metric is undefined (balanced accuracy needs up and down DEGs) and for the split-half ceiling, which also needs >= 5 DEGs in its half. `—` = not scored there. The third report (changed vs unchanged genes) has its own headline metric and panel rule, stated in its section; its statistics are computed the same way.

## Full effect

Shared panel: **191** perturbations (filtered own 193, all own 194).

| method | filtered (primary) n | filtered (primary) median [95% CI] | Δ [95% CI] | p raw / Holm | all n | all median [95% CI] | Δ [95% CI] | p raw / Holm |
|---|---:|---|---|---|---:|---|---|---|
| **scLDM_s0** (reference) | 190 | 0.934 [0.913, 0.945] |  |  | 190 | 0.938 [0.915, 0.949] |  |  |
| scLDM_s1 | 190 | 0.926 [0.901, 0.942] | +0.001 [+0.000, +0.005] | 0.0036 / 0.011 | 190 | 0.927 [0.904, 0.946] | +0.001 [+0.000, +0.004] | 0.0044 / 0.022 |
| scLDM_s2 | 190 | 0.934 [0.911, 0.945] | +0.000 [+0.000, +0.003] | 0.25 / 0.25 | 190 | 0.932 [0.910, 0.943] | +0.000 [+0.000, +0.002] | 0.085 / 0.17 |
| knn | 190 | 0.938 [0.916, 0.950] | -0.003 [-0.008, +0.000] | 0.099 / 0.2 | 190 | 0.940 [0.928, 0.955] | -0.005 [-0.009, +0.000] | 0.18 / 0.18 |
| mlp | 190 | 0.892 [0.875, 0.906] | +0.022 [+0.014, +0.029] | 6.3e-07 / 4.4e-06 | 190 | 0.910 [0.885, 0.925] | +0.011 [+0.004, +0.018] | 0.0015 / 0.0091 |
| generic | 190 | 0.859 [0.835, 0.875] | +0.078 [+0.064, +0.088] | 1.5e-17 / 1.8e-16 | 190 | 0.855 [0.840, 0.879] | +0.071 [+0.059, +0.082] | 5.2e-16 / 6.3e-15 |
| transfer | 190 | 0.821 [0.810, 0.829] | +0.097 [+0.084, +0.117] | 4.1e-15 / 4.5e-14 | 190 | 0.830 [0.820, 0.839] | +0.078 [+0.066, +0.096] | 1.2e-12 / 1.1e-11 |
| prior | 190 | 0.800 [0.783, 0.817] | +0.135 [+0.126, +0.141] | 4.3e-23 / 5.6e-22 | 190 | 0.805 [0.792, 0.816] | +0.133 [+0.125, +0.140] | 7.9e-23 / 1e-21 |
| zo1_A1 | 190 | 0.849 [0.835, 0.871] | +0.061 [+0.047, +0.075] | 1e-09 / 1e-08 | 190 | 0.875 [0.866, 0.888] | +0.045 [+0.030, +0.058] | 1.1e-05 / 9e-05 |
| zo1_A2_default | 190 | 0.888 [0.878, 0.905] | +0.035 [+0.022, +0.048] | 0.00018 / 0.00073 | 190 | 0.907 [0.896, 0.918] | +0.024 [+0.014, +0.036] | 0.034 / 0.13 |
| zo1_A2_selected | 190 | 0.889 [0.879, 0.907] | +0.035 [+0.022, +0.045] | 0.00013 / 0.00063 | 190 | 0.906 [0.893, 0.918] | +0.024 [+0.016, +0.039] | 0.035 / 0.13 |
| zo1_A3_default | 190 | 0.952 [0.942, 0.960] | -0.011 [-0.018, -0.005] | 1.4e-08 / 1.3e-07 | 190 | 0.963 [0.953, 0.971] | -0.018 [-0.027, -0.011] | 7e-14 / 7e-13 |
| zo1_A3_selected | 190 | 0.954 [0.938, 0.962] | -0.011 [-0.017, -0.005] | 2.5e-08 / 2e-07 | 190 | 0.963 [0.954, 0.971] | -0.019 [-0.028, -0.011] | 1.6e-14 / 1.8e-13 |
| scLDM_s0 (shuffled) | 190 | 0.704 [0.661, 0.729] | +0.205 [+0.165, +0.225] | 1.2e-26 / 1.8e-25 | 190 | 0.701 [0.655, 0.728] | +0.204 [+0.161, +0.236] | 1.4e-26 / 1.9e-25 |
| scLDM_s1 (shuffled) | 190 | 0.695 [0.658, 0.721] | +0.220 [+0.186, +0.242] | 2.2e-27 / 3.5e-26 | 190 | 0.688 [0.651, 0.723] | +0.227 [+0.179, +0.247] | 3.8e-27 / 6.1e-26 |
| scLDM_s2 (shuffled) | 190 | 0.703 [0.664, 0.734] | +0.218 [+0.171, +0.246] | 2.7e-26 / 3.7e-25 | 190 | 0.693 [0.667, 0.724] | +0.223 [+0.178, +0.242] | 9.6e-27 / 1.4e-25 |
| noise ceiling (split-half) | 154 | 0.966 [0.959, 0.969] | -0.016 [-0.027, -0.002] | 6e-06 / 3.6e-05 | 154 | 0.963 [0.957, 0.968] | -0.008 [-0.024, +0.000] | 0.00013 / 0.00088 |

Own panels: each version's own >= 5-DEG perturbations, as freeze_results.py would report that eval dir alone.

| method | filtered (primary) n | filtered (primary) median [95% CI] | all n | all median [95% CI] |
|---|---:|---|---:|---|
| scLDM_s0 | 191 | 0.933 [0.913, 0.944] | 192 | 0.938 [0.915, 0.949] |
| scLDM_s1 | 191 | 0.926 [0.900, 0.941] | 192 | 0.929 [0.907, 0.946] |
| scLDM_s2 | 191 | 0.934 [0.909, 0.944] | 192 | 0.933 [0.912, 0.944] |
| knn | 191 | 0.936 [0.916, 0.951] | 192 | 0.939 [0.926, 0.955] |
| mlp | 191 | 0.890 [0.875, 0.905] | 192 | 0.910 [0.884, 0.924] |
| generic | 191 | 0.858 [0.833, 0.875] | 192 | 0.854 [0.833, 0.877] |
| transfer | 191 | 0.821 [0.810, 0.830] | 192 | 0.830 [0.820, 0.841] |
| prior | 191 | 0.800 [0.783, 0.818] | 192 | 0.805 [0.793, 0.816] |
| zo1_A1 | 191 | 0.849 [0.834, 0.871] | 192 | 0.875 [0.866, 0.888] |
| zo1_A2_default | 191 | 0.887 [0.877, 0.904] | 192 | 0.907 [0.896, 0.917] |
| zo1_A2_selected | 191 | 0.888 [0.879, 0.906] | 192 | 0.906 [0.893, 0.918] |
| zo1_A3_default | 191 | 0.951 [0.941, 0.960] | 192 | 0.963 [0.955, 0.971] |
| zo1_A3_selected | 191 | 0.953 [0.938, 0.961] | 192 | 0.964 [0.956, 0.971] |
| scLDM_s0 (shuffled) | 191 | 0.703 [0.661, 0.725] | 192 | 0.701 [0.655, 0.724] |
| scLDM_s1 (shuffled) | 191 | 0.694 [0.650, 0.721] | 192 | 0.688 [0.650, 0.725] |
| scLDM_s2 (shuffled) | 191 | 0.703 [0.664, 0.732] | 192 | 0.693 [0.667, 0.726] |
| noise ceiling (split-half) | 156 | 0.965 [0.959, 0.969] | 154 | 0.963 [0.957, 0.968] |

- in the filtered panel only (2): GART, SETX
- in the all panel only (3): GFER, RRP15, USP10

## Perturbation-specific component (shared response projected out)

Shared panel: **190** perturbations (filtered own 192, all own 193).

| method | filtered (primary) n | filtered (primary) median [95% CI] | Δ [95% CI] | p raw / Holm | all n | all median [95% CI] | Δ [95% CI] | p raw / Holm |
|---|---:|---|---|---|---:|---|---|---|
| **scLDM_s0** (reference) | 189 | 0.770 [0.730, 0.793] |  |  | 189 | 0.762 [0.743, 0.784] |  |  |
| scLDM_s1 | 189 | 0.755 [0.715, 0.787] | +0.001 [+0.000, +0.008] | 0.087 / 0.17 | 189 | 0.750 [0.729, 0.780] | +0.000 [+0.000, +0.005] | 0.29 / 0.59 |
| scLDM_s2 | 189 | 0.774 [0.746, 0.799] | +0.000 [+0.000, +0.005] | 0.66 / 0.66 | 189 | 0.766 [0.734, 0.790] | -0.002 [-0.008, +0.003] | 0.19 / 0.57 |
| knn | 189 | 0.820 [0.792, 0.833] | -0.031 [-0.044, -0.017] | 1.1e-05 / 4.5e-05 | 189 | 0.808 [0.768, 0.831] | -0.025 [-0.037, -0.008] | 0.0006 / 0.0024 |
| mlp | 189 | 0.731 [0.711, 0.750] | +0.030 [+0.015, +0.038] | 0.00037 / 0.0011 | 189 | 0.744 [0.722, 0.758] | +0.021 [-0.003, +0.032] | 0.47 / 0.59 |
| generic | — | — |  |  | — | — |  |  |
| transfer | 189 | 0.659 [0.646, 0.682] | +0.074 [+0.043, +0.119] | 1.9e-08 / 1.5e-07 | 189 | 0.680 [0.663, 0.692] | +0.067 [+0.044, +0.101] | 5.9e-06 / 4.7e-05 |
| prior | 189 | 0.524 [0.513, 0.543] | +0.230 [+0.202, +0.255] | 5.5e-28 / 8.2e-27 | 189 | 0.515 [0.503, 0.531] | +0.240 [+0.201, +0.262] | 2.3e-27 / 3e-26 |
| zo1_A1 | 189 | 0.675 [0.660, 0.703] | +0.060 [+0.031, +0.100] | 3.9e-06 / 2e-05 | 189 | 0.696 [0.674, 0.715] | +0.065 [+0.027, +0.084] | 0.0002 / 0.00099 |
| zo1_A2_default | 189 | 0.668 [0.650, 0.694] | +0.075 [+0.032, +0.120] | 1.1e-06 / 6.6e-06 | 189 | 0.684 [0.663, 0.703] | +0.057 [+0.031, +0.105] | 4.1e-05 / 0.00025 |
| zo1_A2_selected | 189 | 0.666 [0.650, 0.688] | +0.079 [+0.033, +0.123] | 7.6e-07 / 5.3e-06 | 189 | 0.685 [0.657, 0.700] | +0.055 [+0.031, +0.106] | 3e-05 / 0.00021 |
| zo1_A3_default | 189 | 0.850 [0.832, 0.865] | -0.063 [-0.079, -0.051] | 1.9e-21 / 2.1e-20 | 189 | 0.853 [0.839, 0.874] | -0.065 [-0.080, -0.058] | 7.3e-23 / 7.3e-22 |
| zo1_A3_selected | 189 | 0.839 [0.825, 0.861] | -0.062 [-0.084, -0.047] | 3.2e-19 / 3.2e-18 | 189 | 0.853 [0.840, 0.873] | -0.067 [-0.081, -0.056] | 3.9e-23 / 4.3e-22 |
| scLDM_s0 (shuffled) | 189 | 0.482 [0.464, 0.505] | +0.236 [+0.206, +0.278] | 4.1e-26 / 5e-25 | 189 | 0.486 [0.462, 0.502] | +0.236 [+0.201, +0.273] | 2.5e-26 / 3.1e-25 |
| scLDM_s1 (shuffled) | 189 | 0.493 [0.467, 0.511] | +0.243 [+0.208, +0.274] | 8e-27 / 1.1e-25 | 189 | 0.487 [0.463, 0.513] | +0.233 [+0.202, +0.284] | 8.9e-28 / 1.3e-26 |
| scLDM_s2 (shuffled) | 189 | 0.489 [0.464, 0.506] | +0.238 [+0.201, +0.271] | 1e-26 / 1.4e-25 | 189 | 0.491 [0.455, 0.505] | +0.246 [+0.197, +0.265] | 1.7e-27 / 2.4e-26 |
| noise ceiling (split-half) | 154 | 0.849 [0.833, 0.874] | -0.086 [-0.107, -0.035] | 3.5e-11 / 3.2e-10 | 153 | 0.833 [0.820, 0.856] | -0.041 [-0.094, -0.019] | 3.3e-08 / 3e-07 |

Own panels: each version's own >= 5-DEG perturbations, as freeze_results.py would report that eval dir alone.

| method | filtered (primary) n | filtered (primary) median [95% CI] | all n | all median [95% CI] |
|---|---:|---|---:|---|
| scLDM_s0 | 190 | 0.767 [0.729, 0.794] | 191 | 0.762 [0.742, 0.783] |
| scLDM_s1 | 190 | 0.754 [0.714, 0.787] | 191 | 0.750 [0.729, 0.780] |
| scLDM_s2 | 190 | 0.772 [0.746, 0.799] | 191 | 0.766 [0.734, 0.790] |
| knn | 190 | 0.821 [0.795, 0.833] | 191 | 0.803 [0.768, 0.831] |
| mlp | 190 | 0.730 [0.711, 0.750] | 191 | 0.745 [0.724, 0.758] |
| generic | — | — | — | — |
| transfer | 190 | 0.659 [0.643, 0.682] | 191 | 0.680 [0.663, 0.692] |
| prior | 190 | 0.524 [0.514, 0.543] | 191 | 0.515 [0.503, 0.531] |
| zo1_A1 | 190 | 0.675 [0.658, 0.703] | 191 | 0.697 [0.676, 0.717] |
| zo1_A2_default | 190 | 0.667 [0.650, 0.694] | 191 | 0.685 [0.664, 0.706] |
| zo1_A2_selected | 190 | 0.664 [0.651, 0.690] | 191 | 0.687 [0.657, 0.702] |
| zo1_A3_default | 190 | 0.850 [0.832, 0.864] | 191 | 0.854 [0.839, 0.874] |
| zo1_A3_selected | 190 | 0.838 [0.822, 0.861] | 191 | 0.854 [0.840, 0.874] |
| scLDM_s0 (shuffled) | 190 | 0.481 [0.464, 0.502] | 191 | 0.486 [0.463, 0.508] |
| scLDM_s1 (shuffled) | 190 | 0.491 [0.466, 0.510] | 191 | 0.487 [0.463, 0.512] |
| scLDM_s2 (shuffled) | 190 | 0.491 [0.466, 0.506] | 191 | 0.491 [0.455, 0.502] |
| noise ceiling (split-half) | 156 | 0.848 [0.833, 0.873] | 153 | 0.833 [0.820, 0.856] |

- not scored in filtered: generic
- in the filtered panel only (2): GART, SETX
- not scored in all: generic
- in the all panel only (3): GFER, RRP15, USP10

## Changed vs unchanged genes

Does the predicted effect **size** separate the genes that change from the genes that clearly do not? (The reports above score the direction, on DEGs only.) Per perturbation, `detect_auroc` is the AUROC of |predicted effect| for its changed genes (the DEGs) against its unchanged genes (not a DEG, |Δ| < 0.05, padj ≥ 0.5); the genes in between (not significant, but not clearly unaffected) are left out. 0.5 = no separation. The table gives the median over the shared panel. Panel rule of this report: >= 5 scored DEGs **and** >= 20 unchanged genes (target gene excluded) in every version that has the report. The split-half ceiling takes the changed / unchanged labels from half A and |Δ| from half B, and needs both counts in its own half. Not scored here: methods whose output is a direction confidence, not an effect size (mlp, prior).

Shared panel: **191** perturbations (filtered own 193, all own 194).

| method | filtered (primary) n | filtered (primary) median [95% CI] | Δ [95% CI] | p raw / Holm | all n | all median [95% CI] | Δ [95% CI] | p raw / Holm |
|---|---:|---|---|---|---:|---|---|---|
| **scLDM_s0** (reference) | 191 | 0.845 [0.823, 0.864] |  |  | 191 | 0.847 [0.821, 0.865] |  |  |
| scLDM_s1 | 191 | 0.839 [0.814, 0.863] | +0.002 [-0.001, +0.006] | 0.061 / 0.18 | 191 | 0.837 [0.815, 0.861] | +0.002 [+0.000, +0.004] | 0.067 / 0.13 |
| scLDM_s2 | 191 | 0.849 [0.819, 0.865] | +0.001 [-0.002, +0.003] | 0.48 / 0.48 | 191 | 0.849 [0.821, 0.864] | +0.000 [-0.003, +0.003] | 0.4 / 0.4 |
| knn | 191 | 0.879 [0.860, 0.892] | -0.023 [-0.032, -0.018] | 1.4e-14 / 1.3e-13 | 191 | 0.872 [0.856, 0.890] | -0.017 [-0.023, -0.014] | 1.2e-14 / 1.1e-13 |
| mlp | — | — |  |  | — | — |  |  |
| generic | 191 | 0.821 [0.805, 0.832] | +0.021 [+0.010, +0.034] | 0.034 / 0.17 | 191 | 0.817 [0.805, 0.833] | +0.025 [+0.010, +0.035] | 0.016 / 0.047 |
| transfer | 191 | 0.743 [0.731, 0.756] | +0.070 [+0.053, +0.101] | 2.7e-10 / 2.1e-09 | 191 | 0.755 [0.746, 0.769] | +0.067 [+0.053, +0.094] | 3.9e-09 / 3.1e-08 |
| prior | — | — |  |  | — | — |  |  |
| zo1_A1 | 191 | 0.771 [0.754, 0.783] | +0.056 [+0.035, +0.073] | 2.6e-06 / 1.8e-05 | 191 | 0.789 [0.778, 0.799] | +0.047 [+0.025, +0.062] | 7.7e-05 / 0.00054 |
| zo1_A2_default | 191 | 0.841 [0.834, 0.856] | -0.007 [-0.018, +0.014] | 0.058 / 0.18 | 191 | 0.854 [0.841, 0.860] | -0.008 [-0.019, +0.006] | 0.0058 / 0.023 |
| zo1_A2_selected | 191 | 0.842 [0.835, 0.854] | -0.007 [-0.016, +0.014] | 0.046 / 0.18 | 191 | 0.854 [0.843, 0.861] | -0.009 [-0.019, +0.005] | 0.0047 / 0.023 |
| zo1_A3_default | 191 | 0.895 [0.887, 0.906] | -0.040 [-0.048, -0.028] | 5.7e-26 / 7.4e-25 | 191 | 0.897 [0.891, 0.907] | -0.044 [-0.056, -0.034] | 1e-25 / 1.3e-24 |
| zo1_A3_selected | 191 | 0.900 [0.890, 0.911] | -0.046 [-0.054, -0.034] | 1.7e-28 / 2.4e-27 | 191 | 0.899 [0.892, 0.907] | -0.045 [-0.057, -0.035] | 4.1e-26 / 5.7e-25 |
| scLDM_s0 (shuffled) | 191 | 0.679 [0.659, 0.711] | +0.113 [+0.095, +0.135] | 2.5e-21 / 2.8e-20 | 191 | 0.685 [0.656, 0.716] | +0.115 [+0.098, +0.136] | 2e-21 / 2.4e-20 |
| scLDM_s1 (shuffled) | 191 | 0.682 [0.655, 0.710] | +0.118 [+0.095, +0.144] | 4.6e-22 / 5.6e-21 | 191 | 0.685 [0.654, 0.715] | +0.118 [+0.095, +0.138] | 2.3e-21 / 2.6e-20 |
| scLDM_s2 (shuffled) | 191 | 0.687 [0.667, 0.715] | +0.111 [+0.086, +0.129] | 4.4e-21 / 4.4e-20 | 191 | 0.697 [0.667, 0.716] | +0.114 [+0.091, +0.133] | 1.3e-20 / 1.3e-19 |
| noise ceiling (split-half) | 155 | 0.879 [0.871, 0.891] | -0.015 [-0.021, +0.001] | 0.00092 / 0.0055 | 157 | 0.880 [0.869, 0.890] | -0.010 [-0.031, +0.001] | 0.0012 / 0.0071 |

Own panels: each version's own perturbations with >= 5 DEGs and >= 20 unchanged genes.

| method | filtered (primary) n | filtered (primary) median [95% CI] | all n | all median [95% CI] |
|---|---:|---|---:|---|
| scLDM_s0 | 193 | 0.841 [0.823, 0.864] | 194 | 0.846 [0.817, 0.860] |
| scLDM_s1 | 193 | 0.838 [0.814, 0.863] | 194 | 0.833 [0.811, 0.858] |
| scLDM_s2 | 193 | 0.849 [0.817, 0.864] | 194 | 0.847 [0.818, 0.863] |
| knn | 193 | 0.878 [0.859, 0.892] | 194 | 0.871 [0.854, 0.887] |
| mlp | — | — | — | — |
| generic | 193 | 0.821 [0.803, 0.830] | 194 | 0.817 [0.804, 0.831] |
| transfer | 193 | 0.743 [0.731, 0.758] | 194 | 0.756 [0.746, 0.769] |
| prior | — | — | — | — |
| zo1_A1 | 193 | 0.767 [0.754, 0.782] | 194 | 0.789 [0.779, 0.798] |
| zo1_A2_default | 193 | 0.841 [0.834, 0.854] | 194 | 0.854 [0.841, 0.859] |
| zo1_A2_selected | 193 | 0.842 [0.835, 0.854] | 194 | 0.853 [0.842, 0.860] |
| zo1_A3_default | 193 | 0.895 [0.885, 0.905] | 194 | 0.897 [0.891, 0.906] |
| zo1_A3_selected | 193 | 0.899 [0.889, 0.911] | 194 | 0.898 [0.892, 0.907] |
| scLDM_s0 (shuffled) | 193 | 0.679 [0.657, 0.711] | 194 | 0.684 [0.655, 0.715] |
| scLDM_s1 (shuffled) | 193 | 0.682 [0.655, 0.710] | 194 | 0.683 [0.653, 0.713] |
| scLDM_s2 (shuffled) | 193 | 0.687 [0.667, 0.715] | 194 | 0.696 [0.668, 0.716] |
| noise ceiling (split-half) | 158 | 0.877 [0.869, 0.890] | 157 | 0.880 [0.869, 0.890] |

Secondary medians on the shared panel, per version. A gene is called changed if |predicted effect| > τ (τ = 0.1). `three_class_balanced_acc`: mean recall of up-DEGs (predicted > τ), down-DEGs (< −τ) and unchanged genes (|.| ≤ τ); `deg_call_rate` / `unchanged_call_rate`: share of DEGs / unchanged genes called changed; `deg_hit_rate`: share of DEGs called with the correct sign; `abs_pred_*_median`: median |predicted effect| on DEGs / unchanged genes; `detect_auroc_all`: the headline AUROC with every non-DEG (unchanged + grey zone) as the negative class. n = perturbations entering (a metric undefined for a perturbation skips it). These depend on τ and on the scale of the prediction; the headline does not.

filtered (primary):

| method | n | `three_class_balanced_acc` | `deg_call_rate` | `deg_hit_rate` | `unchanged_call_rate` | `abs_pred_deg_median` | `abs_pred_unchanged_median` | `detect_auroc_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scLDM_s0 | 191 | 0.735 | 0.778 | 0.753 | 0.231 | 0.237 | 0.049 | 0.794 |
| scLDM_s1 | 191 | 0.733 | 0.773 | 0.737 | 0.220 | 0.227 | 0.046 | 0.788 |
| scLDM_s2 | 191 | 0.737 | 0.789 | 0.752 | 0.215 | 0.237 | 0.045 | 0.796 |
| knn | 191 | 0.770 | 0.795 | 0.774 | 0.176 | 0.222 | 0.041 | 0.830 |
| generic | 191 | 0.564 | 0.426 | 0.415 | 0.052 | 0.082 | 0.020 | 0.777 |
| transfer | 191 | 0.616 | 0.628 | 0.585 | 0.217 | 0.144 | 0.051 | 0.713 |
| zo1_A1 | 191 | 0.643 | 0.670 | 0.636 | 0.215 | 0.154 | 0.051 | 0.736 |
| zo1_A2_default | 191 | 0.641 | 0.535 | 0.519 | 0.063 | 0.107 | 0.021 | 0.796 |
| zo1_A2_selected | 191 | 0.640 | 0.528 | 0.517 | 0.059 | 0.107 | 0.021 | 0.797 |
| zo1_A3_default | 191 | 0.779 | 0.756 | 0.750 | 0.087 | 0.180 | 0.030 | 0.856 |
| zo1_A3_selected | 191 | 0.772 | 0.744 | 0.740 | 0.081 | 0.178 | 0.027 | 0.854 |
| scLDM_s0 (shuffled) | 191 | 0.460 | 0.400 | 0.313 | 0.088 | 0.077 | 0.028 | 0.654 |
| scLDM_s1 (shuffled) | 191 | 0.470 | 0.393 | 0.316 | 0.104 | 0.074 | 0.029 | 0.642 |
| scLDM_s2 (shuffled) | 191 | 0.484 | 0.430 | 0.333 | 0.089 | 0.084 | 0.029 | 0.652 |
| noise ceiling (split-half) | 155 | 0.781 | 0.895 | 0.887 | 0.398 | 0.319 | 0.078 | 0.839 |

all:

| method | n | `three_class_balanced_acc` | `deg_call_rate` | `deg_hit_rate` | `unchanged_call_rate` | `abs_pred_deg_median` | `abs_pred_unchanged_median` | `detect_auroc_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scLDM_s0 | 191 | 0.725 | 0.778 | 0.752 | 0.233 | 0.234 | 0.050 | 0.789 |
| scLDM_s1 | 191 | 0.727 | 0.776 | 0.727 | 0.221 | 0.227 | 0.046 | 0.791 |
| scLDM_s2 | 191 | 0.732 | 0.762 | 0.737 | 0.219 | 0.230 | 0.045 | 0.798 |
| knn | 191 | 0.757 | 0.750 | 0.738 | 0.147 | 0.189 | 0.035 | 0.826 |
| generic | 191 | 0.534 | 0.355 | 0.343 | 0.034 | 0.070 | 0.018 | 0.773 |
| transfer | 191 | 0.620 | 0.607 | 0.574 | 0.197 | 0.135 | 0.049 | 0.726 |
| zo1_A1 | 191 | 0.663 | 0.654 | 0.622 | 0.187 | 0.152 | 0.048 | 0.755 |
| zo1_A2_default | 191 | 0.641 | 0.517 | 0.504 | 0.055 | 0.107 | 0.019 | 0.809 |
| zo1_A2_selected | 191 | 0.639 | 0.506 | 0.500 | 0.051 | 0.103 | 0.019 | 0.810 |
| zo1_A3_default | 191 | 0.775 | 0.740 | 0.737 | 0.088 | 0.168 | 0.030 | 0.855 |
| zo1_A3_selected | 191 | 0.774 | 0.740 | 0.738 | 0.087 | 0.169 | 0.030 | 0.856 |
| scLDM_s0 (shuffled) | 191 | 0.463 | 0.390 | 0.329 | 0.091 | 0.077 | 0.028 | 0.658 |
| scLDM_s1 (shuffled) | 191 | 0.474 | 0.403 | 0.331 | 0.093 | 0.075 | 0.028 | 0.650 |
| scLDM_s2 (shuffled) | 191 | 0.480 | 0.424 | 0.333 | 0.089 | 0.083 | 0.029 | 0.655 |
| noise ceiling (split-half) | 157 | 0.780 | 0.878 | 0.868 | 0.379 | 0.308 | 0.075 | 0.837 |

- not scored in filtered: mlp, prior
- in the filtered panel only (2): GART, SETX
- not scored in all: mlp, prior
- in the all panel only (3): GFER, RRP15, USP10
