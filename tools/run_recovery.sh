#!/usr/bin/env bash
set -Eeuo pipefail
home=$(realpath "$1")
python=$OHR_PYTHON
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$home/recovery.lock"
flock -n 9
mkdir -p "$home/logs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
if [[ ! -f "$home/results/smoke_resume_v2/PASSED" ]]; then
    if [[ ! -f "$home/results/smoke_resume_v2/resume/last.pt" ]]; then
        "$python" -u -m tools.train_recovery --root "$home" --dataset UIEB --variant S3 \
            --output "$home/results/smoke_resume_v2/resume" --smoke --stop-after 1
    fi
    "$python" -u -m tools.train_recovery --root "$home" --dataset UIEB --variant S3 \
        --output "$home/results/smoke_resume_v2/resume" --smoke --resume
    if [[ ! -f "$home/results/smoke_resume_v2/continuous/summary.json" ]]; then
        "$python" -u -m tools.train_recovery --root "$home" --dataset UIEB --variant S3 \
            --output "$home/results/smoke_resume_v2/continuous" --smoke
    fi
    "$python" - "$home" <<'PY'
import sys
from pathlib import Path
import torch
base = Path(sys.argv[1]) / 'results/smoke_resume_v2'
resumed, continuous = (torch.load(base / run / 'last.pt', map_location='cpu', weights_only=True)
                       for run in ('resume', 'continuous'))
assert resumed['epoch'] == continuous['epoch'] == 2
assert resumed['model']['gate_transition'].item() == 0.5
assert resumed['model']['reliability_strength'].item() == 1.0
assert torch.equal(resumed['rng']['torch'], continuous['rng']['torch'])
assert torch.equal(resumed['rng']['cuda'], continuous['rng']['cuda'])
assert resumed['rng']['python'] == continuous['rng']['python']
assert resumed['rng']['numpy'] == continuous['rng']['numpy']
a, b = (state['optimizer'] for state in (resumed, continuous))
assert a['param_groups'] == b['param_groups']
assert set(a['state']) == set(b['state'])
assert all(torch.equal(a['state'][p]['step'], b['state'][p]['step']) for p in a['state'])
drift = max((resumed['model'][k] - tensor).abs().max().item() for k, tensor in continuous['model'].items())
score_drift = abs(resumed['history'][-1]['val_psnr_db'] - continuous['history'][-1]['val_psnr_db'])
assert drift < 1e-4 and score_drift < 1e-3, (drift, score_drift)
message = f'CUDA BF16 and epoch-boundary resume passed. Max parameter drift={drift:.3g}; validation PSNR drift={score_drift:.3g} dB.'
print(message, flush=True)
(base / 'PASSED').write_text(message + '\n')
PY
fi
"$python" -u -m tools.run_recovery --root "$home" --phase screen
"$python" -u -m tools.run_recovery --root "$home" --phase scratch
