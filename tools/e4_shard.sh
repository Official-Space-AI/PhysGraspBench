#!/bin/bash
# Run shard K of N of the E4 replays on this machine's GPU, one replay at a time: every E4 row of the
# policies in POLICIES, under the four variants (spaceai_benchmark.e4 jobs, an entry's place mod N).
#
# Usage: tools/e4_shard.sh <K> <N> <out root>
# Environment: PY, the venv's Python; SPACEAI_BENCH_COMMIT, the commit run; FROZEN, the frozen set; CARDS, the card
#   folder (default $FROZEN/cards); MESH, the tet mesh; POLICIES, a mode (v1.0, dp) or TASK:POLICY,... (default v1.0);
#   SOURCES, TASK=ROOT or TASK:POLICY=ROOT, comma separated: the evaluation roots whose <policy>-s0/runs/<row_id>/
#   hold the records; REQUIRE_GPU, the GPU type every replay needs (default "NVIDIA H200"; a record made on another
#   type is refused by the replay); RUN_TIMEOUT_S, the most one replay may take (default 5400, 0 for none; a replay
#   stopped by it is FAILED); DRY_RUN=1 prints the commands and changes nothing.
#
# Writes <out root>/<policy>-s0/<variant>/runs/<row_id>/ and logs/<row_id>.log, <out root>/shards/<K>of<N>.log and,
# once, <out root>/e4_manifest.json. A finished replay is skipped; a FAILED one is not run again (no retries; delete
# its folder to rerun it). A replay whose record has not finished yet waits: it is skipped and counted, and runs
# when the shard is started again. An unfinished folder can only be left by an earlier run of this shard, so it moves
# to <policy>-s0/<variant>/preempted/<row_id>_preempted_<UTC time> and the replay runs again.
# <out root>/shards/N, frozen_set_sha256 and policies pin the split on the first start; a shard of another N, frozen
# set or policy list is refused, so two splits never share a replay.
# Exit 0 when every replay of the shard has finished, 1 when some failed, wait or are left, 2 or 3 on a setup error.
set -u
if [ $# -ne 3 ]; then sed -n 2,22p "$0"; exit 2; fi
K=$1; N=$2; OUT=$3
PY=${PY:-python}; FROZEN=${FROZEN:-frozen}; CARDS=${CARDS:-$FROZEN/cards}; DRY=${DRY_RUN:-0}
LIMIT_S=${RUN_TIMEOUT_S:-5400}; GPU=${REQUIRE_GPU:-NVIDIA H200}; POLICIES=${POLICIES:-v1.0}
: "${SPACEAI_BENCH_COMMIT:?set SPACEAI_BENCH_COMMIT to the commit being run}"
: "${MESH:?set MESH to the tet mesh}"; : "${SOURCES:?set SOURCES to the evaluation roots of the records}"
export SPACEAI_BENCH_COMMIT
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
[ -f "$MESH" ] && [ -f "$FROZEN/manifest.json" ] || { echo "[e4] missing mesh or frozen manifest"; exit 2; }
LOG=/dev/null
[ "$DRY" = 1 ] || { mkdir -p "$OUT/shards" && LOG=$OUT/shards/${K}of${N}.log; }
say() { echo "[e4 $K/$N] $*" | tee -a "$LOG"; }

SUMMARY=$(mktemp)
mapfile -t LINES < <("$PY" -m spaceai_benchmark.e4 jobs "$FROZEN" --policies "$POLICIES" --sources "$SOURCES" \
  --out-root "$OUT" --shard "$K/$N" 2> "$SUMMARY")
SET_SHA=$(sed -n 's/.*"frozen_set_sha256": "\([0-9a-f]*\)".*/\1/p' "$SUMMARY")
[ -n "$SET_SHA" ] || { cat "$SUMMARY"; rm -f "$SUMMARY"; echo "[e4] cannot list the replays"; exit 2; }
rm -f "$SUMMARY"
PLAN=$("$PY" -m spaceai_benchmark.e4 plan "$FROZEN" --policies "$POLICIES" --sources "$SOURCES" --out-root "$OUT") \
  || { echo "[e4] cannot write the plan"; exit 2; }
KEY=$(printf '%s' "$PLAN" | "$PY" -c 'import json, sys; print(",".join(json.load(sys.stdin)["policies"]))')

# The first start fixes N, the frozen set and the policies: ln is atomic, so of two machines starting together one wins.
pin() {  # pin <file> <value>
  local tmp="$1.$$"
  echo "$2" > "$tmp" && ln "$tmp" "$1" 2>/dev/null; rm -f "$tmp"
  [ "$(cat "$1")" = "$2" ] || { echo "[e4] $1 holds $(cat "$1"), this shard has $2: refused"; exit 3; }
}
if [ "$DRY" != 1 ]; then
  pin "$OUT/shards/N" "$N"; pin "$OUT/frozen_set_sha256" "$SET_SHA"; pin "$OUT/policies" "$KEY"
  [ -e "$OUT/e4_manifest.json" ] || { printf '%s\n' "$PLAN" > "$OUT/e4_manifest.json.$$" \
    && ln "$OUT/e4_manifest.json.$$" "$OUT/e4_manifest.json" 2>/dev/null; rm -f "$OUT/e4_manifest.json.$$"; }
fi
say "start $(date -u +%FT%TZ) host $(hostname) commit $SPACEAI_BENCH_COMMIT frozen ${SET_SHA:0:16} ${#LINES[@]} replays"

finished() { [ -f "$1/run.json" ] && grep -q '"status": "finished"' "$1/run.json"; }
for line in "${LINES[@]}"; do
  read -r P V CELL ROW CARD SRC RUN <<< "$line"
  PD=$(dirname "$(dirname "$RUN")"); RLOG=$PD/logs/$ROW.log
  finished "$RUN" && continue
  [ -e "$RUN/FAILED" ] && continue
  finished "$SRC" || continue  # the record is not there yet (or failed): the replay waits
  if [ -e "$RUN" ]; then
    STALE=$PD/preempted/${ROW}_preempted_$(date -u +%Y%m%dT%H%M%SZ)
    if [ "$DRY" = 1 ]; then echo "mv $RUN $STALE"; else
      mkdir -p "$PD/preempted" && mv "$RUN" "$STALE" && { [ -f "$RLOG" ] && mv "$RLOG" "$STALE/run.log"; true; } \
        && say "moved the unfinished $P $V $ROW to $STALE"
    fi
  fi
  CMD=("$PY" -m spaceai_benchmark.runner.replay "$SRC" --variant "$V" --frozen-dir "$FROZEN" --cards "$CARDS"
       --mesh "$MESH" --device cuda:0 --require-gpu "$GPU" --out "$RUN")
  if [ "$DRY" = 1 ]; then echo "${CMD[*]}"; continue; fi
  mkdir -p "$PD/runs" "$PD/logs"
  say "$(date -u +%T) $P $V $ROW"
  TO=(); [ "$LIMIT_S" != 0 ] && TO=(timeout --kill-after=60 "$LIMIT_S")
  "${TO[@]}" "${CMD[@]}" > "$RLOG" 2>&1
  rc=$?
  if [ $rc != 0 ]; then
    mkdir -p "$RUN" && echo "$rc" > "$RUN/FAILED"
    why=""; [ $rc = 124 ] && why=" (stopped after $LIMIT_S s)"
    say "FAILED $P $V $ROW rc $rc$why (log $RLOG)"
  fi
done

[ "$DRY" = 1 ] && exit 0
done_n=0; failed_n=0; wait_n=0
for line in "${LINES[@]}"; do
  read -r P V CELL ROW CARD SRC RUN <<< "$line"
  if finished "$RUN"; then done_n=$((done_n + 1))
  elif [ -e "$RUN/FAILED" ]; then failed_n=$((failed_n + 1))
  elif ! finished "$SRC"; then wait_n=$((wait_n + 1)); fi
done
say "end $(date -u +%FT%TZ): $done_n finished, $failed_n failed, $wait_n wait for their record," \
    "$((${#LINES[@]} - done_n - failed_n - wait_n)) left of ${#LINES[@]}"
[ "$done_n" = "${#LINES[@]}" ]
