# Decomposition & calibration-size experiment — how to run

Read `NOTES.md` first (pipeline facts, notation τ vs β/γ, leakage audit, deviations) and
`RESULTS.md` (answers). CPU-only; env `/home/david/anaconda3/envs/scldm/bin/python`; run from this
directory after `../zo1_operator/` has been run end-to-end (this experiment reuses its fitting
matrices, final predictions, selection records and fetched data; nothing existing is modified).

```bash
cd /home/david/PycharmProjects/perturbation-direction-eval/experiments/decomposition
P=/home/david/anaconda3/envs/scldm/bin/python

$P -m pytest test_tensor.py -q        # ANOVA reconstruction/orthogonality/leave-target-out identities
$P tensor.py                          # balanced tensors for filtered+all -> tensor_<v>.npz + sanity json
$P attribution.py                     # component attribution of all methods' predictions (both versions)
$P calibration.py --version filtered  # calibration-size curves + gates + figure (~10 min)
$P record_provenance.py               # provenance.json
```

Outputs: `tables/attribution_{main,per_pert,paired}_<v>.csv`, `tables/gamma_alignment_by_deg_bin_*`,
`tables/calibration_{curve,summary,saturation}_filtered.csv`, `tables/attribution_*` /
`calibration_gates_filtered.json`, `figures/calibration_curve_filtered.{png,pdf}`,
`figures/gamma_alignment_by_deg_bin_<v>.{png,pdf}`, `REFERENCE_AITHYRA.md` (paper extraction),
`data/FETCH_MANIFEST.json` (fetched prediction artefacts + hashes).
