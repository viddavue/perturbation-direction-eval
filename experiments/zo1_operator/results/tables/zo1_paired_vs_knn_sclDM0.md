# Zo-1 operator vs kNN and scLDM seed 0 (paired, shared panel)

Delta = method - comparator on the perturbations both score (> 0 favours the Zo-1 row). 95% percentile bootstrap CI over perturbations (2,000 resamples, seed 0); p = two-sided Wilcoxon signed-rank; Holm within each (report, version) over the four declared comparisons (zo1_A2_selected / zo1_A3_selected x knn / scLDM_s0).

| report | method | comparator | filtered n | filtered delta [95% CI] | filtered p raw / Holm | all n | all delta [95% CI] | all p raw / Holm |
|---|---|---|---:|---|---|---:|---|---|
| full | zo1_A2_selected | knn | 190 | -0.035 [-0.051, -0.021] | 7.5e-06 / 2.3e-05 | 190 | -0.020 [-0.035, -0.002] | 0.031 / 0.061 |
| full | zo1_A2_selected | scLDM_s0 | 190 | -0.035 [-0.045, -0.022] | 0.00013 / 0.00013 | 190 | -0.024 [-0.039, -0.016] | 0.035 / 0.061 |
| full | zo1_A3_selected | knn | 190 | +0.005 [+0.001, +0.015] | 2.2e-05 / 4.5e-05 | 190 | +0.010 [+0.005, +0.021] | 4.2e-11 / 1.3e-10 |
| full | zo1_A3_selected | scLDM_s0 | 190 | +0.011 [+0.005, +0.017] | 2.5e-08 / 9.9e-08 | 190 | +0.019 [+0.011, +0.028] | 1.6e-14 / 6.6e-14 |
| specific | zo1_A2_selected | knn | 189 | -0.136 [-0.166, -0.087] | 1.5e-10 / 4.6e-10 | 189 | -0.116 [-0.145, -0.070] | 1.1e-08 / 2.2e-08 |
| specific | zo1_A2_selected | scLDM_s0 | 189 | -0.079 [-0.123, -0.033] | 7.6e-07 / 7.6e-07 | 189 | -0.055 [-0.106, -0.031] | 3e-05 / 3e-05 |
| specific | zo1_A3_selected | knn | 189 | +0.026 [+0.014, +0.046] | 1.7e-10 / 4.6e-10 | 189 | +0.050 [+0.033, +0.067] | 7.8e-13 / 2.4e-12 |
| specific | zo1_A3_selected | scLDM_s0 | 189 | +0.062 [+0.047, +0.084] | 3.2e-19 / 1.3e-18 | 189 | +0.067 [+0.056, +0.081] | 3.9e-23 / 1.6e-22 |
| unchanged | zo1_A2_selected | knn | 191 | -0.029 [-0.040, -0.017] | 1.7e-06 / 3.4e-06 | 191 | -0.017 [-0.033, -0.006] | 0.00087 / 0.0017 |
| unchanged | zo1_A2_selected | scLDM_s0 | 191 | +0.007 [-0.014, +0.016] | 0.046 / 0.046 | 191 | +0.009 [-0.005, +0.019] | 0.0047 / 0.0047 |
| unchanged | zo1_A3_selected | knn | 191 | +0.015 [+0.009, +0.021] | 3.6e-10 / 1.1e-09 | 191 | +0.019 [+0.009, +0.027] | 1.1e-10 / 3.4e-10 |
| unchanged | zo1_A3_selected | scLDM_s0 | 191 | +0.046 [+0.034, +0.054] | 1.7e-28 / 6.8e-28 | 191 | +0.045 [+0.035, +0.057] | 4.1e-26 / 1.6e-25 |
