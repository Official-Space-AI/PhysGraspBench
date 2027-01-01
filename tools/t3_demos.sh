#!/bin/bash
# PG-T3 demonstrations from the touch-first expert: the seeds FIRST to LAST on one GPU, one
# at a time. A seed draws its grade (in turn), its start row and the fraction of the three true limits the expert gets;
# runner/demos.py says which runs count. A seed is skipped when its fraction is outside
# protocol.DEMO_LIMIT_FRACTION_PG_T3, or when 120 demonstrations of its grade are already there in seed order.
# TASK=PG-T2 makes the PG-T2 ones of tools/b6_demos.sh instead (G3, the force servo), on a GPU that others use too; a
# seed is then skipped when 400 are there.
#
# Usage: tools/t3_demos.sh <cards dir> <mesh.npz> <limits.json> <out dir> <first seed> <last seed>
# Environment: PY, the Python of a Newton 1.8.0 / Warp 1.19.0 environment; SPACEAI_BENCH_COMMIT, the commit run;
#   CAMERAS=0 leaves the videos and lossless images out (default 1; about 300 MB a run, needs ffmpeg with libsvtav1);
#   RUN_TIMEOUT_S, the most one run may take (default 5400); CUDA_VISIBLE_DEVICES picks the GPU;
#   SOLVER, solver steps a frame x iterations, e.g. 60x13 (default: the protocol's); one <out dir> holds one solver;
#   SEEDS, a list of seeds to run in its order instead of FIRST to LAST;
#   TASK, PG-T3 (default) or PG-T2.
# The jaws move evenly over each policy step (--jaw-motion even).
#
# A run is written under <out>/work/<host>-<pid>/ and moved to <out>/runs/demo-NNNNN when it has ended, with FAILED
# beside its log when the program stopped with an error. So runs/ holds whole or marked runs only, any number of these
# scripts can work on other seeds at once, and starting one again runs what is missing. A run cut off from outside
# (machine stopped, timeout) stays under work/ and its seed is run again. Two failed runs in a row stop the script with
# exit 1: that is more likely the machine than the seeds.
set -u
if [ $# -ne 6 ]; then sed -n 2,25p "$0"; exit 2; fi
CARDS=$1; MESH=$2; LIMITS=$3; OUT=$4; FIRST=$5; LAST=$6
PY=${PY:-python}
TASK=${TASK:-PG-T3}
case $TASK in
  PG-T3) PLAN_NAME=pgt3_full ;;
  PG-T2) PLAN_NAME=pgt2_full ;;
  *) echo "TASK is PG-T3 or PG-T2"; exit 2 ;;
esac
TAG=t${TASK#PG-T}
: "${SPACEAI_BENCH_COMMIT:?set SPACEAI_BENCH_COMMIT to the commit being run}"
export SPACEAI_BENCH_COMMIT
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
SOLVE=(); [ -n "${SOLVER:-}" ] && SOLVE=(--solver "$SOLVER")
CAM=(--cameras --record-video --save-images); [ "${CAMERAS:-1}" = 0 ] && CAM=()
[ -f "$MESH" ] && [ -f "$LIMITS" ] || { echo "[$TAG] missing mesh or limits file"; exit 2; }

# The card of every seed, from the package, so the grade rule is written once; also checks the inputs before any run.
PLAN=$("$PY" - "$CARDS" "$LIMITS" "$FIRST" "$LAST" "${CAMERAS:-1}" "${SEEDS:-}" "$TASK" <<'PYEOF'
import sys
from pathlib import Path
from spaceai_benchmark import limits, protocol, tasks
from spaceai_benchmark.runner import cards, n21_rows, video
folder, first, last = Path(sys.argv[1]), int(sys.argv[3]), int(sys.argv[4])
limits.load(sys.argv[2])
if sys.argv[5] == "1":
    video.find_ffmpeg()
t2 = sys.argv[7] == "PG-T2"
objects = tasks.PG_T2.contract.training_objects if t2 else n21_rows.PG_T3_GRADES
lo, hi = protocol.demo_seed_band(sys.argv[7])
for g in objects:
    if cards.load_card(folder / f"{g}.toml")["name"] != g:
        sys.exit(f"{g}.toml is not the {g} card")
for seed in map(int, sys.argv[6].split()) if sys.argv[6] else range(first, last + 1):
    if not lo <= seed <= hi:
        sys.exit(f"{seed} is not a {sys.argv[7]} demonstration seed, {lo} to {hi}")
    if t2:
        print(seed, *objects)
    elif n21_rows.demo_seed_used(seed):
        print(seed, n21_rows.demo_grade(seed))
PYEOF
) || { echo "[$TAG] the inputs are not usable"; exit 2; }

mkdir -p "$OUT/runs" "$OUT/settled" "$OUT/logs"
WORK=$OUT/work/$(hostname)-$$
mkdir -p "$WORK"
log() { echo "[$TAG] $(date '+%F %T %Z') $*" | tee -a "$OUT/$TAG.log"; }
log "start seeds ${SEEDS:-$FIRST to $LAST} solver ${SOLVER:-default}" \
  "commit $SPACEAI_BENCH_COMMIT host $(hostname)"
bad=0
while read -r seed grade; do
  [ -n "$seed" ] || continue
  name=$(printf "demo-%05d" "$seed"); run=$OUT/runs/$name
  [ -e "$run" ] && continue
  "$PY" -m spaceai_benchmark.runner.demos "$OUT"/runs/demo-* --task "$TASK" ${SOLVE[@]+"${SOLVE[@]}"} \
    --need "$seed" > /dev/null 2>&1
  [ $? -eq 3 ] && { log "seed $seed not needed, the $grade demonstrations are complete"; continue; }
  t=$SECONDS
  timeout -k 60 "${RUN_TIMEOUT_S:-5400}" "$PY" -m spaceai_benchmark.runner.run_episode \
    --card "$CARDS/$grade.toml" --mesh "$MESH" --device cuda:0 --plan "$PLAN_NAME" --policy force-servo \
    --demo-seed "$seed" --limits "$LIMITS" --start-state auto --settled-dir "$OUT/settled" ${CAM[@]+"${CAM[@]}"} \
    --save-render --jaw-motion even ${SOLVE[@]+"${SOLVE[@]}"} \
    --out "$WORK/$name" > "$OUT/logs/$name.log" 2>&1 < /dev/null
  rc=$?
  if [ $rc -ge 124 ]; then log "seed $seed cut off (rc $rc), left in $WORK"; exit $rc; fi
  if [ $rc -ne 0 ]; then
    mkdir -p "$WORK/$name"; cp "$OUT/logs/$name.log" "$WORK/$name/FAILED"; bad=$((bad + 1))
  else
    bad=0  # and write the verdict
    "$PY" -m spaceai_benchmark.runner.demos "$WORK/$name" --task "$TASK" ${SOLVE[@]+"${SOLVE[@]}"} > /dev/null 2>&1
  fi
  mv -T "$WORK/$name" "$run" || { log "seed $seed: $run is already there, this run stays in $WORK"; continue; }
  log "seed $seed $grade rc $rc $((SECONDS - t)) s $(cat "$run/demo_verdict.json" 2>/dev/null | cut -c1-600)"
  [ $bad -ge 2 ] && { log "two failed runs in a row, stopping"; exit 1; }
done <<< "$PLAN"
log "end seeds ${SEEDS:-$FIRST to $LAST}"
