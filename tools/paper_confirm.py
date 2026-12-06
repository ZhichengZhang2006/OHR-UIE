"""Evaluate the locked first-seed candidate and run a matched second seed for C2."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ohr.runtime import environment
from tools.paper_compare import KEYS, compare, read
from tools.paper_experiment import DOMAINS, fit, score, write_atomic


def splits_for(rows, names):
    return {s: {d: np.array([i for i, r in enumerate(rows) if r['keep']
                            and r['domain'] == d and r['split'] == s])
                for d in DOMAINS} for s in names}


def archived_test_scores(archive):
    raw, shared = {}, {}
    mapping = {'raw': raw, 'shared': shared}
    with (archive/'per_image.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] not in mapping:
                continue
            domain = mapping[row['method']].setdefault(row['dataset'], {})
            ident = row['id']
            if ident in domain:
                raise ValueError(f'Duplicate archived test identifier: {ident}')
            domain[ident] = [float(row[k]) if k in row else np.nan for k in KEYS]
    return raw, shared


def main(archive, first, output):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    rows = json.loads((archive/'audit.json').read_text())['rows']
    cache = np.load(archive/'images.npy', mmap_mode='r')
    if cache.shape != (len(rows), 2, 256, 256, 3) or cache.dtype != np.uint8:
        raise ValueError('Invalid v1.4 cache.')
    splits = splits_for(rows, ('train', 'val', 'test'))
    first_summary = json.loads((first/'summary.json').read_text())
    protocol = json.loads((first/'protocol.json').read_text())
    thresholds = protocol['thresholds']
    decision = first_summary['decision']
    if not decision['upgrade']:
        raise ValueError('Locked candidate did not pass the development gates.')
    budget = decision['selected_budget']
    output.mkdir(exist_ok=True, parents=True)
    write_atomic(output/'protocol.json', dict(environment=environment(), second_seed=43,
                 budget=budget, first_seed=protocol['seed'], first_run=str(first),
                 archive=str(archive), reuse_archived_test=('v1.4 shared','raw'),
                 thresholds=thresholds))
    locked = first/'F'/f'best_{budget}.pt'
    test_scores = output/'locked_test.csv'
    score(locked, test_scores, cache, splits['test'], rows, thresholds)
    raw, anchor = archived_test_scores(archive)
    candidate = read(test_scores)
    test_result = dict(locked_epoch=json.loads((first/'F/history.json').read_text())['best'][str(budget)]['epoch'],
                       raw=compare(raw, raw, raw), anchor=compare(raw, anchor, raw),
                       candidate=compare(anchor, candidate, raw, bootstrap=True))
    write_atomic(output/'test_summary.json', test_result)
    print('Locked test complete', test_result['candidate']['macro']['psnr'], flush=True)
    raw_val = read(first/'validation/raw.csv')
    val = output/'validation'
    val.mkdir(exist_ok=True)
    for name in ('F','G-blind-q'):
        fit(name, budget, output/name, cache, splits, seed=43)
        score(output/name/f'best_{budget}.pt', val/f'{name}.csv', cache, splits['val'], rows, thresholds)
    second = compare(read(val/'G-blind-q.csv'), read(val/'F.csv'), raw_val, bootstrap=True)
    write_atomic(output/'confirmation.json',
                 {'seed42':first_summary['mechanism']['G-blind-q'], 'seed43':second})
    print('Second seed complete', second['macro']['delta_psnr'], second['ci_psnr'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--first',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.archive,args.first,args.output)
