#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
export PATH=/home/user/Conda/HVI/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export PYTHONPATH="$root/code"
trap 'echo "failed line=$LINENO status=$?" > "$root/eval.status"' ERR
while [[ $(cat status) == control ]]; do sleep 10; done
test "$(cat status)" = validated
date -u
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
echo evaluating > eval.status
python evaluate_v21.py /home/user/ohr_v2_joint_20261217 "$root"
echo done > eval.status
date -u