#!/bin/bash
# One-click demo run: start service → emit one frame each for pure / value_head → generate output → stop service
#
#   bash demo/run.sh                  # Default port for this version
#   WB_PORT=9000 bash demo/run.sh     # Specify port
#   NAVDP_LEWM_PY=/path/to/python bash demo/run.sh   # Specify interpreter
#
# If a service is already running on this port, it will be reused directly (it will not be killed).

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # .../demo
ROOT="$(dirname "$HERE")"                                  # <variant> root

# Variant name = parent directory name
VER="$(basename "$ROOT")"

PY="${NAVDP_LEWM_PY:-python3}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"

case "$VER" in
  3-opf*)              ENTRY="code/brain_server_opf.py"; DEF_PORT=8903 ;;
  2-inverse-dynamics*) ENTRY="code/brain_server.py";     DEF_PORT=8902
        export WB_WM_CKPT="${WB_WM_CKPT:-weights/lewm_invdyn.ckpt}" ;;
  1-fusion*)           ENTRY="code/brain_server.py";     DEF_PORT=8901 ;;
  *)                   ENTRY="code/brain_server.py";     DEF_PORT=8899 ;;
esac
PORT="${WB_PORT:-$DEF_PORT}"

if [ ! -x "$PY" ]; then
  echo "[ERROR] Interpreter $PY not found (can be specified via NAVDP_LEWM_PY)"; exit 1
fi
if [ ! -f "$ROOT/$ENTRY" ]; then
  echo "[ERROR] Entry does not exist: $ROOT/$ENTRY"
  echo "        This version's code/ contains:"; ls "$ROOT/code" 2>/dev/null | head -12
  exit 1
fi

SRV=""
cleanup() { [ -n "$SRV" ] && kill "$SRV" 2>/dev/null; }
trap cleanup EXIT INT TERM

if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  echo "[i] Port $PORT already has a service, reuse directly"
else
  echo "[i] $VER  |  Entry point $ENTRY  |  Port $PORT  |  GPU $GPU"
  [ -n "${WB_WM_CKPT:-}" ] && echo "[i] World model weights: $WB_WM_CKPT"
  cd "$ROOT" || exit 1
  CUDA_VISIBLE_DEVICES="$GPU" WB_PORT="$PORT" PYTHONDONTWRITEBYTECODE=1 \
    "$PY" "$ENTRY" > "/tmp/navdp_lewm_demo_${PORT}.log" 2>&1 &
  SRV=$!
  for _ in $(seq 1 90); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " && break
    sleep 1
  done
  if ! ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "[ERROR] Service did not start, log: /tmp/navdp_lewm_demo_${PORT}.log"
    tail -6 "/tmp/navdp_lewm_demo_${PORT}.log" 2>/dev/null
    exit 1
  fi
fi

echo
"$PY" "$HERE/demo_vis.py" --port "$PORT" --out "$HERE/vis"
RC=$?
echo
echo "[i] Result directory: $HERE/vis"
exit $RC
