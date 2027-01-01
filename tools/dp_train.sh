#!/bin/bash
# Train dp-vision or dp-touch with LeRobot 0.7.0, one GPU, from the converted dataset.
#
# Usage: tools/dp_train.sh <vision|touch> <seed> <steps> [batch]
# Environment: B, the DP work folder (required): the dataset is
#   $B/data/pgt2_b6_<kind> and the output $B/train/dp-<kind>-s<seed>[-b<batch>] with a .train.json beside it;
#   PY, the DP venv's Python (default $B/.venv/bin/python); SPACEAI_BENCH_COMMIT, the commit run;
#   DEVICE (default cuda); DRY_RUN=1 prints the lerobot-train command only.
# The batch defaults to protocol.DP_BATCH (64). An existing output folder is never overwritten.
set -u
if [ $# -lt 3 ] || [ $# -gt 4 ]; then sed -n 2,9p "$0"; exit 2; fi
KIND=$1; SEED=$2; STEPS=$3; BATCH=${4:-}
: "${B:?set B to the DP work folder}"
PY=${PY:-$B/.venv/bin/python}
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
export HF_HUB_OFFLINE=1
ARGS=(run "$KIND" --data "$B/data/pgt2_b6_$KIND" --train-root "$B/train" --seed "$SEED" --steps "$STEPS"
      --device "${DEVICE:-cuda}")
[ -n "$BATCH" ] && ARGS+=(--batch "$BATCH")
[ "${DRY_RUN:-0}" = 1 ] && ARGS+=(--dry-run)
exec "$PY" -m spaceai_benchmark.dp.train "${ARGS[@]}"
