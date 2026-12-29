#!/bin/bash
# Runs actor_gradient_diagnosis.py on the saved stage checkpoints of three stuck and two learning runs.
# Usage: run_gradient_diagnosis.sh <training_script.py> <checkpoint_dir> <episodes_root> <out_dir>
#   checkpoint_dir holds <run>_ep<E>.pt, episodes_root holds <run>/cartpole_swingup/ep_*.npz
set -eu
SCRIPT=$1; CK=$2; EP=$3; OUT=$4; HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python}
mkdir -p "$OUT"
while read -r run ep flag; do
  "$PY" "$HERE/actor_gradient_diagnosis.py" "$SCRIPT" "$CK/${run}_ep$ep.pt" "$EP/$run/cartpole_swingup" "$ep" $flag \
      --seeds 3 --out "$OUT/${run}_ep$ep.json" > /dev/null
  echo "done $run $ep"
done <<LIST
delta_aug_s2 300 --aug
delta_aug_s2 600 --aug
delta_aug_s2 1000 --aug
startup_aug_s6 300 --aug
startup_aug_s7 300 --aug
delta_aug_s0 300 --aug
delta_aug_s0 600 --aug
delta_aug_s0 1000 --aug
delta_basea10g_s2 300
delta_basea10g_s2 600
delta_basea10g_s2 1000
LIST
