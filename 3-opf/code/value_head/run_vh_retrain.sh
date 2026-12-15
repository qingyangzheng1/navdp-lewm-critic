#!/bin/bash
set -u
VH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$VH" || exit 1
PY="${NAVDP_LEWM_PY:-python3}"
LOG="$VH/run_vh_retrain.log"
MARK="$VH/.run_vh_retrain.DONE"
exec >>"$LOG" 2>&1
ts(){ date +"%F %H:%M:%S"; }
export CUDA_VISIBLE_DEVICES=0
echo "===== [vh $(ts)] START retrain (fixed LayerNorm WM) ====="
echo "[vh $(ts)] (1/3) precompute z_cache --force 200ep"
"$PY" train_value_head.py --phase precompute --episodes 200 --force
echo "[vh $(ts)] (2/3) train truth head 200ep"
"$PY" train_value_head.py --phase train --episodes 200
echo "[vh $(ts)] (3/3) train rollout head 100ep 80epoch"
"$PY" train_value_head_rollout.py --episodes 100 --epochs 80
echo "[vh $(ts)] DONE -> new value_head_weights.pt + value_head_rollout_weights.pt"
touch "$MARK"
