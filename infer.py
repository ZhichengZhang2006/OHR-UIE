"""Native-size inference; original dimensions are preserved, no tiled seams."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ohr.data import IMAGE_SUFFIXES,read_rgb,to_tensor
from ohr.model import OHRSmall
from ohr.residual_gate import apply as apply_gate
from ohr.runtime import load_checkpoint,select_device,select_amp,autocast,forward_model,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--amp',default='off',choices=['auto','bf16','fp16','off'])
    p.add_argument('--resize',type=int,default=0,help='0 preserves geometry; >0 forces square images.')
    version = p.add_mutually_exclusive_group()
    version.add_argument('--legacy', action='store_true')
    version.add_argument('--v2', action='store_true', help='Use OHR v2.0 or v2.1 EMA weights')
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--gate', type=Path, help='Optional source-calibrated gate.json paired with this checkpoint.')
    a=p.parse_args();device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(a.cpu_threads)
    if a.v2:
        if a.gate:
            p.error('--gate is for v1 checkpoints only')
        from ohr_v2.evaluate import load_ohr_v2_ckpt
        model, _ = load_ohr_v2_ckpt(Path(a.checkpoint))
        model.to(device).eval()
    else:
        model,_=load_checkpoint(a.checkpoint,device,a.legacy)
    gate = json.loads(a.gate.read_text(encoding='utf-8')) if a.gate else None
    src,out=Path(a.input).resolve(),Path(a.output).resolve()
    if src==out or (src.is_dir() and src in out.parents):raise ValueError('Output must be outside input tree.')
    if not a.v2 and not isinstance(model,OHRSmall) and not a.resize:raise ValueError('Original model: use --resize 256.')
    if src.is_file():pairs=[(src,out)]
    elif src.is_dir():
        pairs=[(f,out/f.relative_to(src).with_suffix('.png')) for f in sorted(src.rglob('*')) if f.suffix.lower() in IMAGE_SUFFIXES]
    else:raise FileNotFoundError(src)
    if not pairs:raise ValueError('No input images.')
    if len({str(v) for _,v in pairs})!=len(pairs):raise ValueError('Output stem collision between image extensions.')
    with torch.inference_mode():
        for source,dest in pairs:
            if dest.suffix.lower()!='.png':raise ValueError('Output must be PNG.')
            if dest.exists():raise FileExistsError(f'Refusing to overwrite {dest}')
            image=read_rgb(source)
            if a.resize:image=image.resize((a.resize,a.resize),Image.Resampling.BILINEAR)
            x=to_tensor(image)[None].to(device)
            with autocast(device,amp):y=forward_model(model,x)
            if gate is not None:
                y, _ = apply_gate(x, y.float().clamp(0, 1), gate)
            if not torch.isfinite(y).all():raise FloatingPointError(f'Nonfinite output for {source}')
            pix=np.rint(y[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
            dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pix).save(dest)
            print(dest)


if __name__=='__main__':main()

