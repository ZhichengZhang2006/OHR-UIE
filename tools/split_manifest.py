"""Group-disjoint random split ONLY when no official split is available.

Image-level random splits require an explicit override and are marked as such.
This tool cannot reconstruct the missing original author's split.
"""
from __future__ import annotations
import argparse,csv,random
from pathlib import Path
from ohr.data import read_manifest
from ohr.runtime import write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--train-ratio',type=float,default=.8);p.add_argument('--val-ratio',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--allow-image-split',action='store_true')
    a=p.parse_args();rows=read_manifest(a.manifest,True)
    if not 0<a.train_ratio<1 or not 0<a.val_ratio<1 or a.train_ratio+a.val_ratio>=1:
        raise ValueError('Require positive train/val/test ratios.')
    missing=any(not r.get('group') for r in rows)
    if missing and not a.allow_image_split:raise ValueError('Missing scene groups. Supply groups or explicitly allow image split for pilot only.')
    if missing:
        for r in rows:r['group']=r['id']
    groups=sorted({r['group'] for r in rows});random.Random(a.seed).shuffle(groups)
    if len(groups)<3:raise ValueError('At least 3 groups required.')
    n=len(groups);nt=max(1,min(n-2,round(n*a.train_ratio)));nv=max(1,min(n-nt-1,round(n*a.val_ratio)))
    sets={'train':set(groups[:nt]),'val':set(groups[nt:nt+nv]),'test':set(groups[nt+nv:])}
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);counts={}
    for name,ss in sets.items():
        subset=[r for r in rows if r['group'] in ss];counts[name]=len(subset)
        with (out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(subset)
    write_json(out/'split_protocol.json',{'seed':a.seed,'source_sha256':sha256(a.manifest),
               'counts':counts,'groups_per_split':{k:len(v) for k,v in sets.items()},
               'image_level_override':missing,'warning':'New split, not the archived split or an official benchmark split.'})
    print(counts)


if __name__=='__main__':main()

