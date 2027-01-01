#!/bin/bash
# Run one policy over the frozen rows of a cell, one run per GPU at a time.
#
# Usage: tools/run_cell.sh <TASK/CELL> <rows.jsonl> <out dir> <gpu,gpu,...> -- <policy arguments of run_episode>
#   e.g. tools/run_cell.sh PG-T2/train frozen/pg-t2/train.jsonl $B/eval/dp-touch-s0/pg-t2-train 0,1,2,3 \
#          -- --policy dp-touch --checkpoint $B/train/dp-touch-s0/checkpoints/last/pretrained_model
# Environment: PY, the Python of the DP venv (Newton 1.8.0, Warp 1.19.0, LeRobot 0.7.0); SPACEAI_BENCH_COMMIT, the
#   commit run; FROZEN, the frozen set folder with its settled states and arm plans (default frozen); CARDS, the card
#   folder (default $FROZEN/cards; a row's card is <card_id>.toml); MESH, the tet mesh; LIMITS, the limits file;
#   CAMERAS=0 runs without cameras (default 1: --cameras --record-video); DRY_RUN=1 prints the commands only.
#
# The rows file lists the rows to run (one JSON object per line with row_id and card_id), e.g. a cell's rows file of
# the frozen set or a few of its lines for a trial; the runner checks each row against the frozen manifest.
# Every listed GPU must have no compute process when the script starts, or it stops without launching anything.
# No waiting and no retries: a failed row gets a FAILED file with its exit code and is not run again; finished rows are
# skipped, so the script can be started again to continue. A row its policy failed (code 3) is a failure of the policy and
# stays in n; one the machine stopped (any other code) has no result yet: delete its folder and run it again.
# <out dir> holds the runs of one checkpoint: with another one, or with a run of another one in it, nothing is run or
# skipped (dp/eval_runs.py, exit 3); it is asked again at the end.
set -u
if [ $# -lt 5 ] || [ "$5" != "--" ]; then sed -n 2,20p "$0"; exit 2; fi
CELL=$1; ROWS=$2; OUT=$3; IFS=, read -r -a GPUS <<< "$4"; shift 5; POLICY_ARGS=("$@")
PY=${PY:-python}
FROZEN=${FROZEN:-frozen}; CARDS=${CARDS:-$FROZEN/cards}
: "${SPACEAI_BENCH_COMMIT:?set SPACEAI_BENCH_COMMIT to the commit being run}"
: "${MESH:?set MESH to the tet mesh}"; : "${LIMITS:?set LIMITS to the limits file}"
export SPACEAI_BENCH_COMMIT
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
CAM=(--cameras --record-video); [ "${CAMERAS:-1}" = 0 ] && CAM=()
DRY=${DRY_RUN:-0}
[ -f "$ROWS" ] && [ -f "$MESH" ] && [ -f "$LIMITS" ] && [ -d "$FROZEN" ] || {
  echo "[cell] missing rows file, mesh, limits file or frozen folder"; exit 2; }
mapfile -t LINES < <($PY -c "import json, sys
for line in open(sys.argv[1]):
    if line.strip():
        r = json.loads(line); print(r['row_id'], r['card_id'])" "$ROWS") || exit 2
[ ${#LINES[@]} -gt 0 ] || { echo "[cell] $ROWS lists no rows"; exit 2; }
POLICY=; ASK=()
for ((i = 0; i + 1 < ${#POLICY_ARGS[@]}; i++)); do
  case ${POLICY_ARGS[$i]} in
    --policy) POLICY=${POLICY_ARGS[$i + 1]} ;;
    --checkpoint) ASK=(--checkpoint "${POLICY_ARGS[$i + 1]}") ;;
  esac
done
[ -n "$POLICY" ] || { echo "[cell] name the policy: -- --policy NAME ..."; exit 2; }
ASK=(--policy "$POLICY" "${ASK[@]}"); [ "$DRY" = 1 ] && ASK+=(--dry-run)
if [ "$DRY" != 1 ]; then
  for gpu in "${GPUS[@]}"; do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$gpu" 2>&1)
    if [ -n "$busy" ]; then echo "[cell] GPU $gpu is not free ($busy); nothing launched"; exit 3; fi
  done
fi
"$PY" -m spaceai_benchmark.dp.eval_runs "$OUT" "${ASK[@]}" || exit
if [ "$DRY" != 1 ]; then
  mkdir -p "$OUT/runs" "$OUT/logs"
  echo "[cell] start $(date '+%F %T %Z') $CELL ${#LINES[@]} rows commit $SPACEAI_BENCH_COMMIT gpus ${GPUS[*]}" \
    "policy ${POLICY_ARGS[*]}" | tee -a "$OUT/cell.log"
fi

worker() {  # worker <slot> <gpu>: rows slot, slot + n, slot + 2n, ...
  local slot=$1 gpu=$2 i rc
  for ((i = slot; i < ${#LINES[@]}; i += ${#GPUS[@]})); do
    local row=${LINES[$i]% *} card=${LINES[$i]#* }
    local run="$OUT/runs/$row"
    if [ -f "$run/run.json" ] && grep -q '"status": "finished"' "$run/run.json"; then continue; fi
    if [ -e "$run" ]; then
      [ -e "$run/FAILED" ] || echo "[cell] $run exists unfinished; not relaunched" | tee -a "$OUT/cell.log"; continue
    fi
    local cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m spaceai_benchmark.runner.run_episode
               --frozen-row "$CELL#$row" --frozen-dir "$FROZEN" --start-state restore --card "$CARDS/$card.toml"
               --mesh "$MESH" --device cuda:0 --limits "$LIMITS" "${CAM[@]}" "${POLICY_ARGS[@]}" --out "$run")
    if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; continue; fi
    echo "[cell] gpu $gpu $(date '+%T') $row" >> "$OUT/cell.log"
    "${cmd[@]}" > "$OUT/logs/$row.log" 2>&1 || {
      rc=$?; mkdir -p "$run" && echo "$rc" > "$run/FAILED"; echo "[cell] FAILED $row rc $rc" | tee -a "$OUT/cell.log"; }
  done
}

if [ "$DRY" = 1 ]; then
  for slot in "${!GPUS[@]}"; do worker "$slot" "${GPUS[$slot]}"; done
  exit 0
fi
for slot in "${!GPUS[@]}"; do worker "$slot" "${GPUS[$slot]}" & done
wait
"$PY" -m spaceai_benchmark.dp.eval_runs "$OUT" "${ASK[@]}" | tee -a "$OUT/cell.log"
[ "${PIPESTATUS[0]}" = 0 ] || exit 3
done_n=$(grep -l '"status": "finished"' "$OUT"/runs/*/run.json 2>/dev/null | wc -l)
failed_n=$(ls "$OUT"/runs/*/FAILED 2>/dev/null | wc -l)
policy_n=$(grep -lx 3 "$OUT"/runs/*/FAILED 2>/dev/null | wc -l)
echo "[cell] end $(date '+%F %T %Z'): $done_n finished, $failed_n failed ($policy_n by the policy) of ${#LINES[@]}" \
  | tee -a "$OUT/cell.log"
