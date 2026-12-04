"""Four-source training with source-only calibration, followed by held-out scoring."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ohr.metrics import paired_metrics
from ohr.residual_gate import apply, features, fit
from ohr.runtime import load_checkpoint, sha256, write_json
from tools.five_domain import DOMAINS, batches, train


@torch.inference_mode()
def calibrate(model, cache, val):
    groups = []
    for ids in val.values():
        ff, ee, cc = [], [], []
        for x, t in batches(cache, ids):
            r = model(x).clamp(0, 1) - x
            error = t - x
            denom = error.square().mean((1, 2, 3)).clamp_min(.0001)
            ff.extend(features(x, r).cpu().numpy())
            ee.extend((r.square().mean((1, 2, 3)) / denom).cpu().numpy())
            cc.extend(((r * error).mean((1, 2, 3)) / denom).cpu().numpy())
        groups.append((np.asarray(ff), np.asarray(ee), np.asarray(cc),
                       np.full(len(ids), 1 / len(ids))))
    return fit(groups)


@torch.inference_mode()
def score(model, cache, ids, rows, state, dest):
    with (dest/'scores.tmp').open('w', newline='') as stream, ThreadPoolExecutor(4) as pool:
        writer = None
        for n, (x, t) in enumerate(batches(cache, ids)):
            y = model(x).clamp(0, 1)
            adaptive, a = apply(x, y, state)
            c = state['constant']
            targets = t.permute(0, 2, 3, 1).cpu().numpy()
            for name, output, alpha in [('raw', x, 0.), ('base', y, 1.), ('fixed', x+c*(y-x), c),
                                        ('adaptive', adaptive, a.tolist())]:
                predictions = output.permute(0, 2, 3, 1).cpu().numpy()
                for j, m in enumerate(pool.map(paired_metrics, predictions, targets)):
                    row = dict(id=rows[ids[n*8+j]]['id'], method=name,
                               alpha=alpha[j] if isinstance(alpha, list) else alpha, **m)
                    if writer is None:
                        writer = csv.DictWriter(stream, row.keys())
                        writer.writeheader()
                    writer.writerow(row)
    (dest/'scores.tmp').replace(dest/'scores.csv')


def main(cache_dir, out):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    rows = json.loads((cache_dir/'audit.json').read_text())['rows']
    cache = np.load(cache_dir/'images.npy', mmap_mode='r')
    assert len(rows) == len(cache)
    for held in DOMAINS:
        dest = out/held
        dest.mkdir(exist_ok=True, parents=True)
        if (dest/'scores.csv').exists():
            continue
        blocked = {h for r in rows if r['domain'] == held for h in r['hashes']}
        splits = {s: {d: np.array([i for i, r in enumerate(rows) if r['domain'] == d
                            and r['split'] == s and r['keep'] and blocked.isdisjoint(r['hashes'])])
                      for d in DOMAINS if d != held} for s in ('train', 'val')}
        ids = [i for i,r in enumerate(rows) if r['domain'] == held and r['split'] == 'test']
        print('Holding out', held, flush=True)
        if not (dest/'ready.json').exists():
            train(dest, cache, splits)
            write_json(dest/'ready.json', {'sha256':sha256(dest/'best.pt'),
                       'counts':{s:{d:len(v) for d,v in ds.items()} for s,ds in splits.items()}})
        model = load_checkpoint(dest/'best.pt', 'cuda')[0].eval()
        state = calibrate(model, cache, splits['val'])
        write_json(dest/'gate.json', state)
        score(model, cache, ids, rows, state, dest)
        print('Completed', held, len(ids), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.cache, args.output)
