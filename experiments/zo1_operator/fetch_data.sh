#!/usr/bin/env bash
# Restore this experiment's INPUT artefacts (fetched read-only from the lab server) so the pipeline can
# be rebuilt or re-run anywhere. Committed outputs (tables/figures/selection/provenance) need none of
# this; you only need it to re-run build_inputs.py -> fit_predict.py -> score_all.py -> make_tables.py
# (zo1_operator) and tensor.py -> attribution.py -> calibration.py (decomposition).
#
# Usage:
#   bash experiments/zo1_operator/fetch_data.sh                # everything (both versions)
#   bash experiments/zo1_operator/fetch_data.sh --primary-only # filtered version only (~210 MB less)
#
# Env overrides: HOST (default student10.ai-lab.jku.at), PORT (5792), RUSER (fleischa),
#   PREP (remote prepared eval dir), GEN (remote scLDM generation dir), PYTHON (for the optional verify).
# Offline alternative (no server access): copy the two data/ dirs verbatim from the machine that has
# them -- experiments/zo1_operator/data (~570 MB: effect caches, truth dirs, frozen eval dirs) and
# experiments/decomposition/data (~28 MB: MLP/prior deltas, scLDM seed predictions). Content checks:
# every fetched file's sha256 is recorded in data/inputs_<v>.manifest.json / FETCH_MANIFEST.json, and
# `VERIFY=1 bash fetch_data.sh` re-runs the build_inputs gates (transfer-identity <= 1e-9 etc.).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DECOMP="$HERE/../decomposition"
HOST=${HOST:-student10.ai-lab.jku.at}; PORT=${PORT:-5792}; RUSER=${RUSER:-fleischa}
PREP=${PREP:-/system/user/studentwork/fleischa/replogle_raw_prepared/eval}
GEN=${GEN:-/system/user/studentwork/fleischa/scldm_generation_20261020/outputs/perturbation_direction/replogle/pred}
PRIMARY_ONLY=0
[ "${1:-}" = "--primary-only" ] && PRIMARY_ONLY=1
SSH="ssh -p $PORT -o BatchMode=yes"

rs() { rsync -a --partial -e "$SSH" "$1" "$2"; }

echo "== zo1_operator: baselines + truth + frozen eval dirs =="
for v in filtered all; do
  [ "$PRIMARY_ONLY" = 1 ] && [ "$v" = all ] && continue
  for d in "baselines_$v" "truth_$v" "truth_${v}_val" "truth_${v}_test" "eval_$v"; do
    rs "$RUSER@$HOST:$PREP/$d" "$HERE/data/$d"
    echo "  ok $d"
  done
done

echo "== decomposition: learned baseline deltas + scLDM generation profiles =="
mkdir -p "$DECOMP/data"
for s in 0 1 2; do
  rs "$RUSER@$HOST:$GEN/test312_w2_ema_seed$s.parquet" "$DECOMP/data/sclDM_pred_seed$s.parquet"
done
for v in filtered all; do
  [ "$PRIMARY_ONLY" = 1 ] && [ "$v" = all ] && continue
  for m in mlp prior; do
    rs "$RUSER@$HOST:$PREP/learned_$v/delta_$m.parquet" "$DECOMP/data/delta_${m}_$v.parquet"
  done
done

if [ "${VERIFY:-0}" = 1 ] && [ -n "${PYTHON:-}" ]; then
  echo "== verify: rebuilding inputs and re-running the content gates =="
  (cd "$HERE/../../.." && "$PYTHON" "$HERE/build_inputs.py")
else
  echo "== skipped verification (set VERIFY=1 PYTHON=/path/to/python to run the build_inputs gates) =="
fi
du -sh "$HERE/data" "$DECOMP/data" 2>/dev/null || true
echo "done."
