#!/bin/bash
# Run closed-loop evaluation in parallel shards and merge the per-shard results.
# Usage: run_parallel.sh <MATERIAL> <MODE> <EPISODES> <NSHARD> <MAX_STEPS> <TAG> [EXTRA] [GPUS]
#   MATERIAL : replica / matterport / hssd
#   MODE     : pure / value_head / value_head64 / old_cost / old_cost64
#   EPISODES : comma-separated scene/traj list
#   NSHARD   : number of parallel server/client shards
#   TAG      : output prefix under wb_results/
#   EXTRA    : extra arguments passed to wb_closedloop_eval.py (for example "--seeds 0")
#   GPUS     : number of GPUs to rotate over (default 4)
set -u

MATERIAL="${1:?usage: run_parallel.sh MATERIAL MODE EPISODES NSHARD MAX_STEPS TAG [EXTRA] [GPUS]}"
MODE="${2:?}"
EPISODES="${3:?}"
NSHARD="${4:-8}"
MAX_STEPS="${5:-800}"
TAG="${6:-eval}"
EXTRA="${7:-}"
GPUS="${8:-4}"

ROOT="${WB_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUTDIR="${WB_OUTDIR:-$ROOT/wb_results}"
WORKDIR="${WB_WORKDIR:-$ROOT/wb_work}"
PY="${WB_PY_HABITAT:-python3}"
SPY="${NAVDP_LEWM_PY:-python3}"
SERVER="${WB_SERVER:-brain_server_opf.py}"
mkdir -p "$OUTDIR" "$WORKDIR"
cd "$ROOT" || exit 1

log() { echo "[$(date '+%H:%M:%S')] $*"; }
port_up() { (echo > "/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1; }

RUNLIST=$(seq 0 $((NSHARD - 1)))
log "Shards to run: $(echo "$RUNLIST" | tr ' ' ',')"

# 1) Start one inference server per shard.
for s in $RUNLIST; do
  PORT=$((8888 + s))
  if port_up "$PORT"; then
    log "[server] :$PORT already running"
  else
    log "[server] starting :$PORT on GPU $((s % GPUS))"
    CUDA_VISIBLE_DEVICES=$((s % GPUS)) OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WB_TORCH_THREADS=4 WB_PORT=$PORT \
      setsid nohup "$SPY" "$ROOT/$SERVER" \
      > "$WORKDIR/server_$PORT.log" 2>&1 < /dev/null &
  fi
done

log "Waiting for servers (max 300 s)..."
for _ in $(seq 1 60); do
  ok=1
  for s in $RUNLIST; do port_up $((8888 + s)) || ok=0; done
  [ "$ok" -eq 1 ] && break
  sleep 5
done
for s in $RUNLIST; do
  if port_up $((8888 + s)); then log "[server] :$((8888 + s)) ready"; else log "[server] :$((8888 + s)) not ready"; fi
done

# 2) Split episodes round-robin across shards.
IFS=',' read -ra EPS <<< "$EPISODES"
declare -a SHARD=()
for idx in "${!EPS[@]}"; do
  s=$((idx % NSHARD))
  SHARD[$s]="${SHARD[$s]:-}${SHARD[$s]:+,}${EPS[$idx]}"
done

# 3) Run one client per shard.
pids=()
for s in $RUNLIST; do
  [ -z "${SHARD[$s]:-}" ] && continue
  PORT=$((8888 + s))
  OUT="$OUTDIR/${TAG}_${MODE}_shard${s}.json"
  LOG="$WORKDIR/${TAG}_${MODE}_shard${s}.log"
  log "[shard $s] :$PORT  $(echo "${SHARD[$s]}" | tr ',' '\n' | wc -l) episodes -> $OUT"
  "$PY" -u wb_closedloop_eval.py --material "$MATERIAL" --mode "$MODE" --port "$PORT" \
      --episodes "${SHARD[$s]}" --max-steps "$MAX_STEPS" --trace $EXTRA \
      --out "$OUT" > "$LOG" 2>&1 &
  pids+=($!)
done

log "All shards started (pids: ${pids[*]}); waiting..."
fail=0
for p in "${pids[@]}"; do
  wait "$p" || { log "shard pid $p exited with a non-zero status"; fail=1; }
done
log "All shards finished (fail=$fail)"

# 4) Merge.
"$PY" merge_closedloop.py --glob "$OUTDIR/${TAG}_${MODE}_shard*.json" \
    --out "$OUTDIR/${TAG}_${MODE}_merged.json" --title "${TAG}/${MODE}"
log "Done -> $OUTDIR/${TAG}_${MODE}_merged.json"
