#!/bin/bash
# Run shard K of N of the DP evaluation on this machine's GPU, one run or one bundle at a time: the
# policies of POLICIES over the frozen rows of TASK (default PG-T2), split by spaceai_benchmark.dp.eval_rows (a
# bundle's place mod N).
#
# Usage: tools/dp_eval_shard.sh <K> <N> <out root>
# Environment: PY, the DP venv's Python; SPACEAI_BENCH_COMMIT, the commit run; FROZEN, the frozen set; CARDS, the
#   card folder (default $FROZEN/cards); MESH, the tet mesh; LIMITS, the limits file; POLICIES, comma separated
#   (default dp-vision,dp-touch; the N21 baselines n21-touch-threshold and n21-fixed-width may be added, and run
#   with LIMITS as their --n21-limits, without cameras unless BASELINE_VIDEO=1); CKPT_VISION and CKPT_TOUCH, the
#   checkpoints (LeRobot pretrained_model folders), needed for the DP policies listed; RUN_TIMEOUT_S, the most one run
#   or bundle may take (default 5400, 0 for none; a run stopped by it is FAILED); SEED, the training seed of
#   the checkpoints (default 0); TOGETHER, how many rows of a policy run side by side in one model
#   (runner/together.py; default 30, which divides the rows of both tasks; 1: each row in a process of its own);
#   DRY_RUN=1 prints the commands and changes nothing; TASK, PG-T2 (default) or PG-T3, whose frozen rows are run;
#   ONE_PROCESS=1, with TOGETHER=1, runs the rows one after another in one Python process (runner/run_rows.py), which
#   loads the kernels and the checkpoint once; a row that fails or runs out of time ends that process, and the next row
#   starts a new one; OMP_NUM_THREADS (default 1), the threads of the host's array code, which gains nothing from more
#   and slows down when runs share a machine;
#   SPACEAI_DP_SAMPLER, how the DP policies sample, such as DDIM-10 (default: as they were trained), and SPACEAI_DP_RUNS,
#   how many steps they answer from one prediction (default 1; dp/policy.py).
#
# Writes <out root>/<policy>-s<SEED>/runs/<row_id>/ and logs/<row_id>.log, and <out root>/shards/<K>of<N>.log; the
# baselines, which have no training seed, write to <policy>-s0.
# A finished row is skipped. A row with a FAILED file, which holds the exit code, is not run again. One its policy failed
# (code 3) is a failure of the policy and stays in n; one the machine stopped (any other code) has no result yet: delete
# its folder to run it again.
# An unfinished folder can only be left by an earlier run of this shard that was stopped, so it moves to
# preempted/<row_id>_preempted_<UTC time> beside runs/ and the row runs again.
# A policy folder holds the runs of one checkpoint: with another one, or with a run of another one in it, nothing is run
# or skipped (dp/eval_runs.py). It is asked again at the end, for the checkpoint may have been replaced meanwhile.
# <out root>/shards/N keeps the N of the first start, and frozen_set_sha256, task, together, sampler and runs in <out root>
# what else it was started with; a shard with another one is refused, so two splits never share a row (remove those files
# only when no shard runs).
# Exit 0 when every row of the shard has finished, 1 when some failed or are left, 2 or 3 on a setup error.
set -u
if [ $# -ne 3 ]; then sed -n 2,35p "$0"; exit 2; fi
K=$1; N=$2; OUT=$3
PY=${PY:-python}; FROZEN=${FROZEN:-frozen}; CARDS=${CARDS:-$FROZEN/cards}; DRY=${DRY_RUN:-0}
LIMIT_S=${RUN_TIMEOUT_S:-5400}; SEED=${SEED:-0}
: "${SPACEAI_BENCH_COMMIT:?set SPACEAI_BENCH_COMMIT to the commit being run}"
: "${MESH:?set MESH to the tet mesh}"; : "${LIMITS:?set LIMITS to the limits file}"
POLICIES=${POLICIES:-dp-vision,dp-touch}
TASK=${TASK:-PG-T2}
for p in ${POLICIES//,/ }; do
  case $p in
    dp-vision) : "${CKPT_VISION:?set CKPT_VISION}" ;;
    dp-touch) : "${CKPT_TOUCH:?set CKPT_TOUCH}" ;;
    n21-touch-threshold|n21-fixed-width) ;;
    *) echo "[shard] unknown policy $p in POLICIES"; exit 2 ;;
  esac
done
export SPACEAI_BENCH_COMMIT OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONPATH=$(cd "$(dirname "$0")/.." && pwd)/src
[ -f "$MESH" ] && [ -f "$LIMITS" ] && [ -f "$FROZEN/manifest.json" ] || {
  echo "[shard] missing mesh, limits file or frozen manifest"; exit 2; }
LOG=/dev/null
[ "$DRY" = 1 ] || { mkdir -p "$OUT/shards" && LOG=$OUT/shards/${K}of${N}.log; }
say() { echo "[shard $K/$N] $*" | tee -a "$LOG"; }

SUMMARY=$(mktemp)
mapfile -t LINES < <("$PY" -m spaceai_benchmark.dp.eval_rows "$FROZEN" --task "$TASK" --shard "$K/$N" \
  --together "${TOGETHER:-30}" --policies "$POLICIES" 2> "$SUMMARY")
SET_SHA=$(sed -n 's/.*"frozen_set_sha256": "\([0-9a-f]*\)".*/\1/p' "$SUMMARY")
[ -n "$SET_SHA" ] || { cat "$SUMMARY"; rm -f "$SUMMARY"; echo "[shard] cannot list the rows"; exit 2; }
rm -f "$SUMMARY"
ckpt_of() { case $1 in dp-vision) echo "$CKPT_VISION" ;; dp-touch) echo "$CKPT_TOUCH" ;; esac; }
folder_of() { case $1 in dp-*) echo "$OUT/$1-s$SEED" ;; *) echo "$OUT/$1-s0" ;; esac; }
for p in ${POLICIES//,/ }; do
  ckpt=$(ckpt_of "$p")
  [ -z "$ckpt" ] || [ -f "$ckpt/config.json" ] || { echo "[shard] no checkpoint at $ckpt"; exit 2; }
done

# The first start fixes N and the frozen set: ln is atomic, so of two machines starting together one wins.
pin() {  # pin <file> <value>
  local tmp="$1.$$"
  echo "$2" > "$tmp" && ln "$tmp" "$1" 2>/dev/null; rm -f "$tmp"
  [ "$(cat "$1")" = "$2" ] || { echo "[shard] $1 holds $(cat "$1"), this shard has $2: refused"; exit 3; }
}
if [ "$DRY" != 1 ]; then pin "$OUT/shards/N" "$N"; pin "$OUT/frozen_set_sha256" "$SET_SHA"; pin "$OUT/task" "$TASK"
  pin "$OUT/together" "${TOGETHER:-30}"; pin "$OUT/sampler" "${SPACEAI_DP_SAMPLER:-as trained}"
  pin "$OUT/runs" "${SPACEAI_DP_RUNS:-1}"; fi
say "start $(date -u +%FT%TZ) host $(hostname) commit $SPACEAI_BENCH_COMMIT $TASK frozen ${SET_SHA:0:16}" \
  "${#LINES[@]} rows"

SERVER=   # the process of run_rows (ONE_PROCESS=1), while there is one
stop_server() {  # let it end; its own exit code is returned
  [ -n "$SERVER" ] || return 0
  local pid=$SERVER
  SERVER=
  exec {TO_ROWS}>&- {FROM_ROWS}<&-
  wait "$pid"
}
one_process() {  # one_process <log> <run_episode arguments>: the run's exit code, 124 when it ran out of time
  local log=$1 rc i limit=() IFS=$'\t'
  shift
  if [ -z "$SERVER" ]; then
    coproc ROWS { exec "$PY" -m spaceai_benchmark.runner.run_rows; }
    SERVER=$ROWS_PID
    exec {FROM_ROWS}<&"${ROWS[0]}" {TO_ROWS}>&"${ROWS[1]}"
    eval "exec ${ROWS[0]}<&- ${ROWS[1]}>&-"
  fi
  (echo "$log$IFS$*" >&"$TO_ROWS")
  [ "$LIMIT_S" = 0 ] || limit=(-t "$LIMIT_S")
  read -r "${limit[@]}" rc <&"$FROM_ROWS"
  i=$?
  if [ $i = 0 ]; then
    [ "$rc" = 0 ] || stop_server
    return "$rc"
  elif [ $i -gt 128 ]; then
    kill "$SERVER"
    for ((i = 0; i < 60; i++)); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER" 2>/dev/null
    stop_server
    return 124
  fi
  stop_server; rc=$?   # it died without an answer
  return $((rc ? rc : 1))
}

GATHERED=()   # TOGETHER: "policy row" of the rows to run next, and their jobs
JOBS=()
note() {  # note <policy> <row> <exit code>
  local folder run why=""
  folder=$(folder_of "$1"); run=$folder/runs/$2
  [ "$3" = 0 ] && return
  mkdir -p "$run" && echo "$3" > "$run/FAILED"
  [ "$3" = 124 ] && why=" (stopped after $LIMIT_S s)"
  say "FAILED $1 $2 rc $3$why (log $folder/logs/$2.log)"
}
run_gathered() {
  [ ${#JOBS[@]} -gt 0 ] || return 0
  local rc i p row code to=()
  [ "$LIMIT_S" != 0 ] && to=(timeout --kill-after=60 "$LIMIT_S")
  say "$(date -u +%T) ${#JOBS[@]} rows together from ${GATHERED[0]}"
  printf '%s\n' "${JOBS[@]}" | "${to[@]}" "$PY" -m spaceai_benchmark.runner.together >> "${LOG%.log}_together.log" 2>&1
  rc=$?
  for i in "${!JOBS[@]}"; do
    read -r p row <<< "${GATHERED[$i]}"
    code=$(sed -n '$s/^EXIT //p' "${JOBS[$i]%%$'\t'*}" 2>/dev/null)
    note "$p" "$row" "${code:-$((rc ? rc : 1))}"
  done
  GATHERED=(); JOBS=()
}

one_checkpoint() {  # stop unless every policy folder holds runs of the checkpoint given and no other
  local p ckpt args why
  for p in ${POLICIES//,/ }; do
    ckpt=$(ckpt_of "$p"); args=(--policy "$p")
    [ -z "$ckpt" ] || args+=(--checkpoint "$ckpt" --seed "$SEED")
    [ "$DRY" = 1 ] && args+=(--dry-run)
    why=$("$PY" -m spaceai_benchmark.dp.eval_runs "$(folder_of "$p")" "${args[@]}" 2>&1) || { say "$why"; exit 3; }
  done
}
one_checkpoint

finished() { [ -f "$1/run.json" ] && grep -q '"status": "finished"' "$1/run.json"; }
for line in "${LINES[@]}"; do
  read -r P CELL ROW CARD <<< "$line"
  case $P in
    dp-vision) PARGS=(--limits "$LIMITS" --cameras --record-video --checkpoint "$CKPT_VISION") ;;
    dp-touch) PARGS=(--limits "$LIMITS" --cameras --record-video --checkpoint "$CKPT_TOUCH") ;;
    n21-touch-threshold|n21-fixed-width)
      PARGS=(--n21-limits "$LIMITS"); [ "${BASELINE_VIDEO:-0}" = 1 ] && PARGS+=(--cameras --record-video) ;;
    *) say "unknown policy $P"; exit 2 ;;
  esac
  PD=$(folder_of "$P"); RUN=$PD/runs/$ROW; RLOG=$PD/logs/$ROW.log
  finished "$RUN" && continue
  [ -e "$RUN/FAILED" ] && continue
  if [ -e "$RUN" ]; then
    STALE=$PD/preempted/${ROW}_preempted_$(date -u +%Y%m%dT%H%M%SZ)
    if [ "$DRY" = 1 ]; then echo "mv $RUN $STALE"; else
      mkdir -p "$PD/preempted" && mv "$RUN" "$STALE" && { [ -f "$RLOG" ] && mv "$RLOG" "$STALE/run.log"; true; } \
        && say "moved the unfinished $P $ROW to $STALE"
    fi
  fi
  CMD=("$PY" -m spaceai_benchmark.runner.run_episode --frozen-row "$CELL#$ROW" --frozen-dir "$FROZEN"
       --start-state restore --card "$CARDS/$CARD.toml" --mesh "$MESH" --device cuda:0 --policy "$P"
       "${PARGS[@]}" --out "$RUN")
  if [ "$DRY" = 1 ]; then echo "${CMD[*]}"; continue; fi
  mkdir -p "$PD/runs" "$PD/logs"
  if [ "${TOGETHER:-30}" -gt 1 ]; then
    [ -z "${GATHERED[0]:-}" ] || [ "${GATHERED[0]%% *}" = "$P" ] || run_gathered
    GATHERED+=("$P $ROW"); JOBS+=("$(IFS=$'\t'; echo "$RLOG$IFS${CMD[*]:3}")")
    [ ${#JOBS[@]} -lt "${TOGETHER:-30}" ] || run_gathered
    continue
  fi
  say "$(date -u +%T) $P $ROW"
  if [ "${ONE_PROCESS:-0}" = 1 ]; then
    one_process "$RLOG" "${CMD[@]:3}"
  else
    TO=(); [ "$LIMIT_S" != 0 ] && TO=(timeout --kill-after=60 "$LIMIT_S")
    "${TO[@]}" "${CMD[@]}" > "$RLOG" 2>&1
  fi
  note "$P" "$ROW" $?
done

run_gathered
stop_server
[ "$DRY" = 1 ] && exit 0
one_checkpoint
done_n=0; failed_n=0; policy_n=0
for line in "${LINES[@]}"; do
  read -r P CELL ROW CARD <<< "$line"
  if finished "$(folder_of "$P")/runs/$ROW"; then done_n=$((done_n + 1))
  elif [ -e "$(folder_of "$P")/runs/$ROW/FAILED" ]; then
    failed_n=$((failed_n + 1))
    [ "$(cat "$(folder_of "$P")/runs/$ROW/FAILED")" = 3 ] && policy_n=$((policy_n + 1))
  fi
done
say "end $(date -u +%FT%TZ): $done_n finished, $failed_n failed ($policy_n by the policy)," \
  "$((${#LINES[@]} - done_n - failed_n)) left of ${#LINES[@]}"
[ "$done_n" = "${#LINES[@]}" ]
