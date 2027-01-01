#!/bin/bash
# PG-T2 demonstrations from the privileged force servo.
# Seeds 0 upward (at most 4,999); each draws its start row and the fraction 0.4 to 1.0 of the true limit the servo
# gets; the servo holds the true F_jaw at 0.7 of it. A demonstration counts when it is placed without going over the
# limit it got (runner/demos.py); the run stops once the kept set is complete.
#
# Usage: tools/b6_demos.sh <tofu_g3.toml> <mesh.npz> <limits.json> <out dir> <gpu,gpu,...>
# Environment: PY, the Python of a Newton 1.8.0 / Warp 1.19.0 environment; SPACEAI_BENCH_COMMIT, the commit run;
#   CAMERAS=1 renders rgb.front and rgb.wrist at every policy step and keeps them twice: videos/*.mp4 (format 2.0, AV1)
#   and images/*.npy (lossless, one row per policy step, about 267 MB a run); it needs ffmpeg with libsvtav1;
#   LAST_SEED, the last seed tried (default 4,999), so a trial can stop after a few seeds;
#   SLOT_BASE and STRIDE, to share the seeds between machines: a machine runs the seeds SLOT_BASE + i + k * STRIDE on its i-th
#   GPU (defaults 0 and its GPU count, one machine for every seed). Give each its own SLOT_BASE so that they cover
#   0 to STRIDE - 1 once; such a machine does not write kept.json, run runner/demos.py --kept after all have ended.
#
# Every listed GPU must have no compute process when the script starts, or it stops without launching anything.
# No waiting and no retries: a failed seed gets a FAILED file in its folder, counts as tried and is not run again.
# Finished seeds are skipped, so the script can be started again to continue.
set -u
if [ $# -ne 5 ]; then sed -n 2,18p "$0"; exit 2; fi
CARD=$1; MESH=$2; LIMITS=$3; OUT=$4; IFS=, read -r -a GPUS <<< "$5"
PY=${PY:-python}
: "${SPACEAI_BENCH_COMMIT:?set SPACEAI_BENCH_COMMIT to the commit being run}"
export SPACEAI_BENCH_COMMIT
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
CAM=""; [ "${CAMERAS:-0}" = 1 ] && CAM="--cameras --record-video --save-images"
LAST_SEED=${LAST_SEED:-4999}
[[ "$LAST_SEED" =~ ^[0-9]+$ ]] && [ "$LAST_SEED" -le 4999 ] || { echo "[b6] LAST_SEED must be 0 to 4999"; exit 2; }
STRIDE=${STRIDE:-${#GPUS[@]}}; SLOT_BASE=${SLOT_BASE:-0}
[[ "$STRIDE$SLOT_BASE" =~ ^[0-9]+$ ]] && [ $((SLOT_BASE + ${#GPUS[@]})) -le "$STRIDE" ] ||
  { echo "[b6] SLOT_BASE + GPU count must not pass STRIDE"; exit 2; }

[ -f "$CARD" ] && [ -f "$MESH" ] && [ -f "$LIMITS" ] || { echo "[b6] missing card, mesh or limits file"; exit 2; }
$PY - "$CARD" "$LIMITS" "${CAMERAS:-0}" <<'PYEOF' || exit 2
import sys
from spaceai_benchmark import limits, tasks
from spaceai_benchmark.runner import cards, video
if sys.argv[3] == "1":
    print(f"[b6] cameras on: {video.find_ffmpeg()}")  # a missing encoder would fail every seed after its settle
card = cards.load_card(sys.argv[1])
if card["name"] not in tasks.PG_T2.contract.training_objects:
    sys.exit(f"[b6] {card['name']} is not a PG-T2 training object")
data, digest = limits.load(sys.argv[2])
obj = next(o for o in tasks.PG_T2.objects if o.id == card["name"])
value = limits.given_to_policy(data, "one", obj.species, obj.grade)
print(f"[b6] {card['name']}, limits {data['version']} sha256 {digest[:12]}, true limit given {value} N")
PYEOF
for gpu in "${GPUS[@]}"; do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$gpu" 2>&1)
  if [ -n "$busy" ]; then echo "[b6] GPU $gpu is not free ($busy); nothing launched"; exit 3; fi
done
mkdir -p "$OUT/runs" "$OUT/settled" "$OUT/logs"
echo "[b6] start $(date '+%F %T %Z') commit $SPACEAI_BENCH_COMMIT gpus ${GPUS[*]} slots $SLOT_BASE+ of $STRIDE" | tee -a "$OUT/b6.log"

complete() { $PY -m spaceai_benchmark.runner.demos "$OUT"/runs/demo-* > /dev/null 2>&1; }

worker() {  # worker <slot> <gpu>: seeds slot, slot + STRIDE, slot + 2 STRIDE, ...
  local slot=$1 gpu=$2 seed
  for ((seed = slot; seed <= LAST_SEED; seed += STRIDE)); do
    complete && return 0
    local run; run=$(printf "%s/runs/demo-%05d" "$OUT" "$seed")
    if [ -f "$run/run.json" ] && grep -q '"status": "finished"' "$run/run.json"; then continue; fi
    if [ -e "$run" ]; then
      [ -e "$run/FAILED" ] || echo "[b6] $run exists unfinished; not relaunched" | tee -a "$OUT/b6.log"; continue
    fi
    echo "[b6] gpu $gpu $(date '+%T') seed $seed" >> "$OUT/b6.log"
    CUDA_VISIBLE_DEVICES=$gpu $PY -m spaceai_benchmark.runner.run_episode \
      --card "$CARD" --mesh "$MESH" --device cuda:0 --plan pgt2_full --policy force-servo --demo-seed "$seed" \
      --limits "$LIMITS" --start-state auto --settled-dir "$OUT/settled" $CAM --out "$run" \
      > "$OUT/logs/demo-$(printf %05d "$seed").log" 2>&1 || {
        mkdir -p "$run" && touch "$run/FAILED"; echo "[b6] FAILED seed $seed" | tee -a "$OUT/b6.log"; }
  done
}

for slot in "${!GPUS[@]}"; do worker "$((SLOT_BASE + slot))" "${GPUS[$slot]}" & done
wait
if [ "$STRIDE" != "${#GPUS[@]}" ]; then
  echo "[b6] end $(date '+%F %T %Z') slots $SLOT_BASE+ of $STRIDE; kept.json is written once every machine has ended" | tee -a "$OUT/b6.log"
  exit 0
fi
$PY -m spaceai_benchmark.runner.demos "$OUT"/runs/demo-* --kept "$OUT/kept.json" | tee -a "$OUT/b6.log"
echo "[b6] end $(date '+%F %T %Z'); kept set: $OUT/kept.json" | tee -a "$OUT/b6.log"
