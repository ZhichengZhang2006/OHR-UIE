"""Paired/unpaired inference and per-image metrics under an explicit protocol."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ohr.data import read_manifest,read_rgb,to_tensor
from ohr.model import OHRSmall
from ohr.metrics import paired_metrics,no_reference_metrics
from ohr.runtime import load_checkpoint,select_device,select_amp,autocast,forward_model,write_json,sha256,environment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--amp',default='off',choices=['off','auto','bf16','fp16'])
    p.add_argument('--geometry',choices=['resize','native'],default='resize');p.add_argument('--side',type=int,default=256)
    p.add_argument('--unpaired',action='store_true');p.add_argument('--quantize',action='store_true')
    p.add_argument('--save-images',action='store_true');p.add_argument('--legacy',action='store_true')
    p.add_argument('--diagnostics',action='store_true',help='Record per-level mean reliability and gain/noise summaries.')
    p.add_argument('--niqe',action='store_true',help='Optional pyiqa dependency; may download metric weights.')
    p.add_argument('--cpu-threads',type=int,default=4)
    a=p.parse_args();device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(a.cpu_threads)
    model,ck=load_checkpoint(a.checkpoint,device,a.legacy)
    if not isinstance(model,OHRSmall) and a.geometry=='native':raise ValueError('Use resize protocol for original model.')
    rows=read_manifest(a.manifest,not a.unpaired);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    niqe=None
    if a.niqe:
        import pyiqa
        niqe=pyiqa.create_metric('niqe',device=device)
    result=[]
    with torch.inference_mode():
        for i,row in enumerate(rows):
            raw=read_rgb(row['input']);target=None
            if not a.unpaired:
                target=read_rgb(row['target'])
                if target.size!=raw.size:raise ValueError(f'Geometry mismatch: {row["id"]}')
            if a.geometry=='resize':
                raw=raw.resize((a.side,a.side),Image.Resampling.BILINEAR)
                if target is not None:target=target.resize((a.side,a.side),Image.Resampling.BILINEAR)
            x=to_tensor(raw)[None].to(device)
            with autocast(device,amp):
                if a.diagnostics:y,aux=forward_model(model,x,True)
                else:y=forward_model(model,x);aux={}
            if not torch.isfinite(y).all():raise FloatingPointError(f'Nonfinite output for {row["id"]}')
            unclipped=y.float();y=unclipped.clamp(0,1)
            if a.quantize:y=(y*255).round()/255
            pred=y[0].permute(1,2,0).cpu().numpy()
            values={'id':row['id'],'input':row['input'],
                    'out_of_range_fraction':float(((unclipped<0)|(unclipped>1)).float().mean())}
            if aux:
                for j,q in enumerate(aux['q_mean'][0]):values[f'q_level{j+1}']=float(q)
                gain=aux['log_gain'].exp()
                values.update(gain_min=float(gain.min()),gain_max=float(gain.max()),gain_mean=float(gain.mean()),
                              noise_scale_mean=float(aux['log_noise_scale'].exp().mean()))
                for channel,sigma in zip('rgb',aux['sigma_ref'][0]):values[f'sigma_proxy_{channel}']=float(sigma)
            if target is not None:values.update(paired_metrics(pred,np.asarray(target,dtype=np.float32)/255))
            values.update(no_reference_metrics(pred))
            if niqe is not None:values['niqe_pyiqa']=float(niqe(y))
            if a.save_images:
                # Generated ordinal names avoid path traversal/duplicate id-stem collisions.
                rel=f'images/{i:06d}.png';dest=out/rel;dest.parent.mkdir(exist_ok=True)
                Image.fromarray(np.rint(pred*255).astype(np.uint8)).save(dest)
                values['saved_image']=rel
            result.append(values)
    with (out/'per_image.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    numeric=[k for k,v in result[0].items() if isinstance(v,(float,int))]
    mean={k:float(np.mean([r[k] for r in result])) for k in numeric}
    write_json(out/'summary.json',{'count':len(result),'mean':mean,'protocol':vars(a),
              'checkpoint_sha256':sha256(a.checkpoint),'manifest_sha256':sha256(a.manifest),
              'environment':environment(),'checkpoint_is_smoke_test':ck.get('smoke_test',False),
              'warning':'No-reference metrics have fixed local conventions; not historical Excel-compatible by assumption.'})
    print(mean)


if __name__=='__main__':main()

