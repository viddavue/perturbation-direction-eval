# Zo-1 operator experiment — how to run

Question: does the closed-form Zo-1 transport operator (arXiv 2612.04139, Eqs. 7–9) add anything over
the repo's kNN / transfer baselines and the released scLDM on the HepG2 held-out knockdown benchmark?
Read `NOTES.md` (pipeline facts, discrepancies, leakage audit) and `RESULTS.md` (verdict) first.

Everything runs CPU-only with the repo's conda env
(`PYTHON=/home/david/anaconda3/envs/scldm/bin/python`) from the repository root; no existing code or
result is modified (data fetches are read-only copies into `data/`, git-excluded via `.git/info/exclude`).

```bash
cd /home/david/PycharmProjects/perturbation-direction-eval
P=/home/david/anaconda3/envs/scldm/bin/python
E=experiments/zo1_operator

$P -m pytest $E/test_zo1op.py -q          # operator unit tests (incl. equivalence to the released zo1 code)
$P $E/build_inputs.py                     # effects caches + split -> X/Y fitting matrices (gates 1-2)
$P $E/fit_predict.py                      # ladder A1/A2 + 36-config grid: val & test predictions
$P $E/score_all.py                        # gate 3 (reproduce frozen scores) -> val grid -> select -> test eval
$P $E/make_tables.py                      # extended Table 2/3, win fractions, merged per-knockdown CSVs
$P $E/make_figures.py                     # DEG-binned figures (house style)
$P $E/record_provenance.py                # provenance.json (git, versions, sha256 of inputs/outputs)
```

Stage markers live in `logs/*.done`; re-running `score_all.py` skips finished stages (`--force` reruns,
`--stages a,b` selects). Key outputs: `results/tables/` (main + paired tables), `results/figures/`,
`results/per_knockdown_scores_merged.csv`, `selection/selection_<v>.json` (pre-registered rule applied),
`data/inputs_<v>.manifest.json` (gate receipts). `config/selection_rule.md` was written before any
scoring ran; `NOTES.md` §5 lists every place where the task spec and the repo/release differ.
