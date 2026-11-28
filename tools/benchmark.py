"""Measure on YOUR device. Training timings exclude disk IO/validation/checkpointing."""
from __future__ import annotations
import argparse,time
import numpy as np
import torch
from ohr.model import build_model,OHRSmall
from ohr.losses import compute_loss
from ohr.runtime import load_config,select_device,select_amp,autocast,forward_model,write_json,environment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/small.yaml');p.add_argument('--mode',choices=['train','infer'],default='train')
    p.add_argument('--device',default='auto');p.add_argument('--amp',default='auto',choices=['auto','off','bf16','fp16'])
    p.add_argument('--height',type=int,default=256);p.add_argument('--width',type=int,default=256)
    p.add_argument('--microbatch',type=int,default=4);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--steps',type=int,default=20)
    p.add_argument('--output',default='reports/benchmark.json');p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--train-count',type=int,default=0);p.add_argument('--epochs',type=int,default=64)
    a=p.parse_args()
    if min(a.batch,a.microbatch,a.steps)<1 or a.microbatch>a.batch or a.warmup<0:raise ValueError('Invalid benchmark arguments.')
    cfg=load_config(a.config);device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(a.cpu_threads)
    m=build_model(cfg.get('model')).to(device)
    if isinstance(m,OHRSmall):m.set_reliability_strength(1)
    # Conv MACs only, not marketed as total FLOPs. Includes repeated shared heads.
    macs=[];handles=[]
    for module in m.modules():
        if isinstance(module,torch.nn.Conv2d):
            def hook(mod,inp,out):
                macs.append(out.numel()*(mod.in_channels//mod.groups)*mod.kernel_size[0]*mod.kernel_size[1])
            handles.append(module.register_forward_hook(hook))
    with torch.inference_mode():m(torch.rand(1,3,a.height,a.width,device=device))
    for h in handles:h.remove()
    optimizer=None
    if a.mode=='train':
        m.train();optimizer=torch.optim.AdamW(m.parameters(),lr=1e-4)
    else:m.eval()
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and amp=='fp16')
    x=torch.rand(a.batch,3,a.height,a.width,device=device);target=torch.rand_like(x)
    def run_once():
        if a.mode=='infer':
            with torch.inference_mode(),autocast(device,amp):y=forward_model(m,x).clamp(0,1)
            return
        optimizer.zero_grad(set_to_none=True)
        for k in range(0,a.batch,a.microbatch):
            xx,tt=x[k:k+a.microbatch],target[k:k+a.microbatch]
            with autocast(device,amp):y,aux=forward_model(m,xx,True)
            loss,_=compute_loss(y,tt,xx,aux,cfg['loss'])
            scaler.scale(loss*(len(xx)/a.batch)).backward()
        scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        scaler.step(optimizer);scaler.update()
    for _ in range(a.warmup):run_once()
    if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(a.steps):
        if device.type=='cuda':torch.cuda.synchronize()
        t=time.perf_counter();run_once()
        if device.type=='cuda':torch.cuda.synchronize()
        times.append(time.perf_counter()-t)
    throughput=a.batch/float(np.mean(times))
    report={'environment':environment(),'arguments':vars(a),'amp_effective':amp,
            'parameters':sum(v.numel() for v in m.parameters()),'conv_macs_per_image':sum(macs),
            'conv_only_gflops_multiply_add_2':2*sum(macs)/1e9,
            'median_batch_ms':float(np.median(times)*1000),'p95_batch_ms':float(np.percentile(times,95)*1000),
            'images_per_second':throughput,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None,
            'scope':'Synthetic device-resident RGB; includes model/loss/backward/optimizer in train, excludes data IO/validation. PyTorch memory excludes driver context.'}
    if a.train_count and a.mode=='train':
        report['model_only_hours_for_budget']=a.train_count*a.epochs/throughput/3600
        report['warning']='Not a wall-clock prediction: add measured data, validation and checkpointing times.'
    write_json(a.output,report);print(report)


if __name__=='__main__':main()

