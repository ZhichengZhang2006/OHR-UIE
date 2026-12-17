#!/usr/bin/env bash
set -euo pipefail
root=/home/user/ohr_v2_joint_20261217
cd "$root/code"
export PATH=/home/user/Conda/HVI/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>"$root/active.lock"
flock -n 9 || exit 1
trap 'echo "failed line=$LINENO status=$?" > "$root/status"' ERR
date -u
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,torch.cuda.get_device_name())"
common=(--data-root "$root/data" --mode joint --ablation full --batch-size 16 --seed 42 --num-workers 2 --val-every 5)
if [[ ! -f "$root/smoke/summary.json" ]]; then
  echo smoke > "$root/status"
  python -m ohr_v2.train "${common[@]}" --epochs 2 --samples-per-domain 16 --run-dir "$root/smoke" 2>&1 | tee "$root/smoke.log"
fi
echo train > "$root/status"
python -m ohr_v2.train "${common[@]}" --epochs 160 --samples-per-domain 1024 --run-dir "$root/joint" 2>&1 | tee -a "$root/train.log"
echo evaluate > "$root/status"
python -m ohr_v2.evaluate --ckpt "$root/joint/best_ema.pt" --data-root "$root/data" --out "$root/test.json" 2>&1 | tee -a "$root/eval.log"
date -u
echo done > "$root/status"