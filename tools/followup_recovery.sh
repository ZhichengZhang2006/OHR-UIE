#!/usr/bin/env bash
set -Eeuo pipefail
home=$(realpath "$1")
python=$OHR_PYTHON
data_root=/home/user/UnderWaterDataset
detector_root=/home/user/Dete-UIE
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$home/recovery.lock"
flock 9
status=0
if [[ -f "$home/results/screen/decision.json" ]]; then
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    "$python" -u -m tools.evaluate_recovery --root "$home" --data-root "$data_root" || status=1
    env PYTHONPATH="$home/eval-deps:$detector_root:$detector_root/deps" \
        YOLO_CONFIG_DIR="$home/ultralytics" "$python" -u -m tools.detect_recovery \
        --root "$home" --detector-root "$detector_root" --data-root "$data_root" || status=1
fi
"$python" -u -m tools.report_recovery --root "$home" --output "$home/report"
printf '%s\n' "$status" > "$home/results/followup_exit_status"
exit "$status"
