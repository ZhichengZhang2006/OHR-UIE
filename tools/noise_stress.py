"""Create held-out DIGITAL RGB-noise stress sets, not physical sensor simulations.

Noise is added to original degraded inputs, NOT to targets. Existing noise is
unknown. Sigma is specified before clipping/PNG quantization. Never use a final
held-out test stress set to tune q_floor/noise priors.
"""
from __future__ import annotations
import argparse,csv,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from ohr.data import read_manifest,read_rgb
from ohr.runtime import write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--sigmas',type=float,nargs='+',default=[0.,.01,.02,.04]);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();rows=read_manifest(a.manifest,True);out=Path(a.output).resolve()
    if any(s<0 or s>.2 for s in a.sigmas):raise ValueError('Sigma must be in [0,.2] for this diagnostic.')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output directory must be empty.')
    out.mkdir(parents=True,exist_ok=True)
    for sigma in a.sigmas:
        folder=out/f'sigma_{sigma:.4f}';folder.mkdir();records=[]
        for i,row in enumerate(rows):
            source=np.asarray(read_rgb(row['input']),dtype=np.float32)/255
            seed=a.seed+int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)
            z=np.random.default_rng(seed).normal(size=source.shape)
            degraded=(source+sigma*z).clip(0,1)
            file=folder/f'{i:06d}.png';Image.fromarray(np.rint(degraded*255).astype(np.uint8)).save(file)
            records.append({'id':row['id'],'input':str(file),'target':row['target'],'group':row.get('group','')})
        with (out/f'sigma_{sigma:.4f}.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write_json(out/'protocol.json',{'source_manifest_sha256':sha256(a.manifest),'sigmas_before_clipping':a.sigmas,
                'seed':a.seed,'domain':'gamma-encoded RGB digital stress, not physical raw noise',
                'warning':'No claim of real-world noise calibration. Do not tune on test stress data.'})


if __name__=='__main__':main()

