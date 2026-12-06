"""Replay the shared-training recipe for the paper budget curve and matched controls."""
import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ohr.metrics import paired_metrics
from ohr.model import build_model
from ohr.runtime import atomic_save, environment, load_checkpoint, seed_everything, write_json
from tools.five_domain import DOMAINS, PER_DOMAIN, batches, train_epoch, validation

BUDGETS = (64, 128, 256)
SCHEDULE = 256
SEED = 42
LOSS = ('Charbonnier', 'Box5 SSIM with per-image output-gradient balancing')
MODES = {'F': {}, 'G-blind-q': {'gain_blind_q': True}, 'Q-mean': {'spatial_mean_q': True}}
METRICS = ('psnr_db', 'ssim_gaussian11', 'deltae00')
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def write_atomic(path, data):
    temporary = path.with_suffix('.tmp')
    write_json(temporary, data)
    os.replace(temporary, path)


def input_cast(images):
    values = np.log(images.mean(axis=(1, 2), dtype=np.float64) / 255 + 1e-6)
    return np.linalg.norm(values - values.mean(axis=1, keepdims=True), axis=1)


def gradient(luminance):
    center = luminance[:-1, :-1]
    return luminance[:-1, 1:] - center, luminance[1:, :-1] - center


def diagnostic_thresholds(cache, split):
    rng = np.random.default_rng(SEED)
    casts, strengths = [], []
    for indices in split.values():
        sampled = rng.choice(indices, 128, replace=False)
        pairs = cache[sampled]
        casts.extend(input_cast(pairs[:, 0]))
        positive = []
        for target in pairs[:, 1]:
            dx, dy = gradient((target @ LUMA) / 255)
            strength = np.hypot(dx, dy)
            positive.extend(rng.choice(strength[strength > 0], 96, replace=True)
                            if np.any(strength > 0) else [])
        strengths.extend(rng.choice(positive, 4096, replace=True))
    return {'cast': float(np.quantile(casts, 2/3)),
            'edge': np.quantile(strengths, [.20, .50]).tolist()}


def measures(pred, target, cast, thresholds):
    result = paired_metrics(pred, target)
    dx, dy = gradient(target @ LUMA)
    px, py = gradient(pred @ LUMA)
    strength = np.hypot(dx, dy)
    error = np.abs(px-dx) + np.abs(py-dy)
    lower, upper = thresholds['edge']
    weak = error[(strength >= lower) & (strength <= upper)]
    flat = error[strength < lower]
    return dict(**result, cast=float(cast), high_cast=int(cast >= thresholds['cast']),
                weak_edge=float(weak.mean()) if weak.size else '',
                low_gradient=float(flat.mean()) if flat.size else '')


@torch.inference_mode()
def score(checkpoint, path, cache, split, rows, thresholds):
    if path.exists():
        return
    model = load_checkpoint(checkpoint, 'cuda')[0].eval() if checkpoint else None
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream, ThreadPoolExecutor(4) as pool:
        writer = None
        for domain, indices in split.items():
            for batch_idx, (x, target) in enumerate(batches(cache, indices)):
                output = x if model is None else model(x).clamp(0, 1)
                predictions, references = (t.permute(0, 2, 3, 1).cpu().numpy()
                                           for t in (output, target))
                ids = indices[batch_idx*8:batch_idx*8+len(x)]
                casts = input_cast(cache[ids, 0])
                tasks = ((p, t, c, thresholds) for p,t,c in zip(predictions, references, casts))
                for index, data in zip(ids, pool.map(lambda v: measures(*v), tasks)):
                    row = dict(domain=domain, id=rows[index]['id'], **data)
                    if writer is None:
                        writer = csv.DictWriter(stream, row.keys())
                        writer.writeheader()
                    writer.writerow(row)
    os.replace(temporary, path)


def fit(mode, end, out, cache, splits, seed=SEED):
    out.mkdir(exist_ok=True)
    last_path = out/'last.pt'
    seed_everything(seed)
    model = build_model(MODES[mode]).cuda()
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 307149
    assert all(getattr(model.config, name) == val for name,val in MODES[mode].items())
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    history = []
    seen = {d:set() for d in DOMAINS}
    best = {}
    seconds = 0.
    if last_path.exists():
        last = torch.load(last_path, map_location='cpu', weights_only=True)
        if last['mode'] != mode or last['end'] != end or last.get('seed', SEED) != seed:
            raise ValueError('Resume configuration differs.')
        model.load_state_dict(last['model'])
        opt.load_state_dict(last['optimizer'])
        history = last['history']
        seen = {d:set(ids) for d,ids in last['seen'].items()}
        best = last['best']
        seconds = last['seconds']
    for epoch in range(len(history)+1, end+1):
        start = time.monotonic()
        rng = np.random.default_rng(seed + epoch)
        picks = {d:rng.choice(splits['train'][d], PER_DOMAIN, replace=False) for d in DOMAINS}
        for d, ids in picks.items():
            seen[d].update(ids.tolist())
        order = np.concatenate(list(picks.values()))
        rng.shuffle(order)
        lr = (.001 * epoch / 3 if epoch <= 3 else
              .00004 + .00096 * (1 + math.cos(math.pi * (epoch-4)/(SCHEDULE-4))) / 2)
        loss = train_epoch(model, opt, cache, order, rng, epoch, lr)
        seconds += time.monotonic() - start
        record = dict(epoch=epoch, lr=lr, loss=loss)
        window = next((b for b in BUDGETS if b-7 <= epoch <= b <= end), None)
        if window:
            scores = validation(model, cache, splits['val'])
            macro = float(np.mean(list(scores.values())))
            if not np.isfinite(macro):
                raise ValueError(f'Nonfinite validation PSNR in {mode} at epoch {epoch}.')
            record.update(val=scores, macro_psnr=macro)
            # Persist history and the expected best epoch; a resumed run can overwrite
            # any uncommitted best checkpoint made after its last saved state.
            if window not in best or macro > best[window]['macro_psnr']:
                best[window] = record
                atomic_save(dict(model=model.state_dict(), model_config=vars(model.config),
                                 epoch=epoch, mode=mode), out/f'best_{window}.pt')
            if epoch == window:
                atomic_save(dict(model=model.state_dict(), model_config=vars(model.config),
                                 epoch=epoch, mode=mode), out/f'endpoint_{window}.pt')
        history.append(record)
        if epoch % 4 == 0 or window or epoch == 1:
            atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), mode=mode,
                             end=end, seed=seed, history=history, seen={d:sorted(v) for d,v in seen.items()},
                             best=best, seconds=seconds), last_path)
            write_atomic(out/'progress.json', dict(last=record, updates=epoch*160,
                                                   train_seconds=seconds, best=best))
        if epoch in BUDGETS:
            write_atomic(out/f'coverage_{epoch}.json',
                         {d:{'exposures': epoch*PER_DOMAIN, 'unique_ids':len(seen[d]),
                             'eligible':len(splits['train'][d])} for d in DOMAINS})
            print(mode, 'budget', epoch, 'best', best[epoch]['epoch'],
                  round(best[epoch]['macro_psnr'],4), 'train seconds', round(seconds), flush=True)
    write_atomic(out/'history.json', {'epochs':history, 'seconds':seconds, 'best':best})
    return best


def main(archive, output):
    from tools.paper_compare import decide, summarize
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    audit = json.loads((archive/'audit.json').read_text())
    rows = audit['rows']
    cache = np.load(archive/'images.npy', mmap_mode='r')
    if cache.shape != (len(rows), 2, 256, 256, 3) or cache.dtype != np.uint8:
        raise ValueError('Invalid archived sample cache.')
    splits = {s:{d:np.array([i for i,r in enumerate(rows)
                           if r['keep'] and r['domain']==d and r['split']==s])
                 for d in DOMAINS} for s in ('train','val')}
    counts = {s:{d:len(v) for d,v in domains.items()} for s,domains in splits.items()}
    if counts != {s:json.loads((archive/'results.json').read_text())['counts'][s] for s in splits}:
        raise ValueError('Archived counts do not match the audited cache.')
    for d, indices in splits['val'].items():
        if len({rows[i]['id'] for i in indices}) != len(indices):
            raise ValueError(f'Duplicate validation IDs in {d}.')
    output.mkdir(exist_ok=True, parents=True)
    val = output/'validation'
    val.mkdir(exist_ok=True)
    metadata = output/'protocol.json'
    if metadata.exists():
        thresholds = json.loads(metadata.read_text())['thresholds']
    else:
        thresholds = diagnostic_thresholds(cache, splits['train'])
        write_atomic(metadata, dict(commit=os.environ.get('OHR_PAPER_COMMIT','local'),
                                    seed=SEED, archive=str(archive),
                                    counts=counts, archive_manifests=audit['manifest_hashes'],
                                    environment=environment(), thresholds=thresholds, loss=LOSS,
                                    schedule=SCHEDULE, batch=8, microbatch=4, amp='bf16'))
    fit('F', SCHEDULE, output/'F', cache, splits)
    for name, ckpt in [('raw', None), ('v14', archive/'best.pt'),
                       *((f'F_{b}', output/'F'/f'best_{b}.pt') for b in BUDGETS)]:
        score(ckpt, val/f'{name}.csv', cache, splits['val'], rows, thresholds)
    decision = decide(val, BUDGETS)
    write_atomic(output/'decision.json', decision)
    chosen = decision['selected_budget']
    print('Development decision', 'upgrade', decision['upgrade'], 'matched budget', chosen, flush=True)
    for name in ('G-blind-q', 'Q-mean'):
        fit(name, chosen, output/name, cache, splits)
        score(output/name/f'best_{chosen}.pt', val/f'{name}.csv', cache, splits['val'], rows, thresholds)
    write_atomic(output/'summary.json', summarize(val, decision))
    print('First-seed queue complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.output)
