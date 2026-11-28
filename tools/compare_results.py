"""Paired-image bootstrap; NOT a confidence interval over training seeds."""
from __future__ import annotations
import argparse,csv
import numpy as np
from ohr.runtime import write_json


def read(path):
    with open(path,encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate ids.')
    return {r['id']:r for r in rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True)
    p.add_argument('--metric',default='psnr_db');p.add_argument('--resamples',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',default='reports/comparison.json')
    a=p.parse_args()
    if a.resamples<100:raise ValueError('Use at least 100 resamples.')
    b,c=read(a.baseline),read(a.candidate)
    if set(b)!=set(c):raise ValueError('Image ids differ; do not silently compare intersections.')
    delta=np.array([float(c[k][a.metric])-float(b[k][a.metric]) for k in sorted(b)])
    if not np.isfinite(delta).all():raise ValueError('Nonfinite paired differences, inspect identical-image PSNR.')
    rng=np.random.default_rng(a.seed)
    samples=np.empty(a.resamples)
    for i in range(a.resamples):samples[i]=rng.choice(delta,size=len(delta),replace=True).mean()
    result={'metric':a.metric,'count':len(delta),'candidate_minus_baseline_mean':float(delta.mean()),
            'paired_image_bootstrap95':np.quantile(samples,[.025,.975]).tolist(),
            'note':'Image-level resampling only; training randomness and sequence correlation need separate analysis.'}
    write_json(a.output,result);print(result)


if __name__=='__main__':main()

