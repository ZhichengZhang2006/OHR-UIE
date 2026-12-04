"""Summarize paired held-out tests, preserving dataset weights."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

DOMAINS = ('UIEB', 'LSUI', 'EUVP-s', 'EUVP-d', 'UFO')
METHODS = ('raw', 'base', 'fixed', 'adaptive')


def summarize(root):
    domains = {}
    rng = np.random.default_rng(42)
    bootstrap = []
    for domain, expected in zip(DOMAINS, (89, 428, 219, 555, 120)):
        folder = root/domain
        with (folder/'scores.csv').open() as f:
            rows = list(csv.DictReader(f))
        data = {k: [r for r in rows if r['method'] == k] for k in METHODS}
        assert len(rows) == expected * 4
        raw_ids = [r['id'] for r in data['raw']]
        assert len(set(raw_ids)) == expected
        for k in METHODS:
            assert [r['id'] for r in data[k]] == raw_ids
        item = {}
        samples = {}
        for k in METHODS:
            v = {key: np.array([float(r[key]) for r in data[k]]) for key in
                 ('psnr_db','ssim_gaussian11','deltae00','alpha')}
            assert all(np.isfinite(a).all() for a in v.values())
            samples[k] = v['psnr_db']
            item[k] = {key: float(a.mean()) for key,a in v.items()}
            item[k]['worse_pct'] = float(100*(samples[k] < samples['raw']).mean())
            item[k]['gain'] = float((samples[k]-samples['raw']).mean())
        indices = rng.integers(0, expected, size=(10000, expected))
        draws = []
        for k in ('base','fixed'):
            delta = samples['adaptive']-samples[k]
            dist = delta[indices].mean(1)
            draws.append(dist)
            item['adaptive_minus_'+k] = [float(delta.mean()), *np.percentile(dist,[2.5,97.5]).tolist()]
        bootstrap.append(draws)
        domains[domain] = item
    means = {k: {metric: float(np.mean([domains[d][k][metric] for d in DOMAINS]))
                 for metric in domains['UIEB'][k]} for k in METHODS}
    dist = np.mean(bootstrap, axis=0)
    result = dict(datasets=domains, macro=means,
                  macro_paired_ci=dict(zip(('adaptive_minus_base','adaptive_minus_fixed'),
                                           np.percentile(dist,[2.5,97.5],axis=1).T.tolist())))
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    print(json.dumps(summarize(p.parse_args().root)['macro'],indent=2))
