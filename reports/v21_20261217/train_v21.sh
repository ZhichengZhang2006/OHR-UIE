#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
cd "$root/code"
export PATH=/home/user/Conda/HVI/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
trap 'echo "failed line=$LINENO status=$?" > "$root/status"' ERR
parent=/home/user/ohr_v2_joint_20261217
date -u
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
for arm in refined control; do
  echo "$arm" > "$root/status"
  python -m ohr_v2.refine "$parent" "$root" "$arm"
done
date -u
echo validated > "$root/status"