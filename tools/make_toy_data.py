"""Generate tiny synthetic data to test software plumbing, NOT UIE performance."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from ohr.runtime import load_config,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='examples/toy');p.add_argument('--side',type=int,default=48)
    a=p.parse_args();root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(123)
    for split,n in [('train',8),('val',3),('test',3)]:
        rows=[]
        for i in range(n):
            yy,xx=np.meshgrid(np.linspace(0,1,a.side),np.linspace(0,1,a.side),indexing='ij')
            rgb=np.stack([xx,yy,.25+.4*np.sin((xx+yy)*8)],-1)
            rgb=(rgb+.05*rng.normal(size=rgb.shape)).clip(0,1)
            # Simple synthetic cast, explicitly not an underwater rendering model.
            raw=(rgb*np.array([.65,.8,.9])+np.array([.02,.07,.10])).clip(0,1)
            target=root/f'{split}_{i}_target.png';input_path=root/f'{split}_{i}_input.png'
            Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(target)
            Image.fromarray(np.rint(raw*255).astype(np.uint8)).save(input_path)
            rows.append([f'{split}_{i}',input_path.name,target.name,f'{split}_{i}'])
        with (root/f'{split}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['id','input','target','group']);w.writerows(rows)
    cfg=load_config('configs/small.yaml')
    cfg['data']['synthetic_smoke_data']=True
    cfg['data'].update(train_manifest=str(root/'train.csv'),val_manifest=str(root/'val.csv'),side=a.side)
    cfg['train'].update(epochs=2,batch=3,microbatch=2,amp='off',reliability_start=0,reliability_ramp=1,warmup_epochs=0,selection_start_epoch=1)
    cfg['run_dir']=str(root/'run')
    (root/'toy.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    write_json(root/'NOTICE.json',{'purpose':'synthetic software smoke tests ONLY','not_a_real_UIE_benchmark':True})
    print(root/'toy.yaml')


if __name__=='__main__':main()

