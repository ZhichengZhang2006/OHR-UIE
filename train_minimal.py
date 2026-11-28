"""Train from explicit paired manifests. Resume is supported at epoch boundaries."""
from __future__ import annotations
import argparse
import csv
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ohr.data import PairedDataset
from tools.minimal_loss import compute_loss, load_config, EpochDiagnostics
from ohr.model import build_model, ModelConfig, OHRSmall
from ohr.runtime import (select_device,select_amp,autocast,seed_everything,
                         environment,write_json,sha256,forward_model,atomic_save)



def append_epoch_records(history, diagnostics, row, diag):
    with history.open('a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow(row)
    with diagnostics.open('a', encoding='utf-8') as file:
        file.write(json.dumps(diag, allow_nan=False) + '\n')


def restore_epoch_records(history, diagnostics, checkpoint, run):
    completed = checkpoint["epoch"] + 1
    records = (
        (history, lambda line: int(line.split(",", 1)[0]),
         [",".join(map(str, checkpoint["history_row"])) + "\n"], 1),
        (diagnostics, lambda line: json.loads(line)["epoch"],
         [json.dumps(checkpoint["loss_diagnostics"], allow_nan=False) + "\n"], 0),
    )
    for path, read_epoch, final_row, header in records:
        data = path.read_text(encoding="utf-8").splitlines(keepends=True) if path.exists() else []
        stable = data[header:]
        prior = stable[:completed-1]
        if len(prior) != completed-1 or any(read_epoch(line) != i for i, line in enumerate(prior, 1)):
            raise ValueError(f"Invalid prior epoch records in {path}")
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("".join(data[:header] + prior + final_row), encoding="utf-8")
        temporary.replace(path)
    if checkpoint["epoch"] == checkpoint["best_epoch"]:
        atomic_save(checkpoint, run / "best.pt")


def write_summary(run,best_epoch,best,completed,smoke):
    write_json(run/'summary.json',{'best_epoch':best_epoch+1,'best_validation_psnr_db':best,
                                  'completed_epochs':completed,'smoke_test':smoke})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--amp',choices=['auto','bf16','fp16','off'])
    parser.add_argument('--run-dir')
    parser.add_argument('--resume',help='Epoch-boundary last.pt checkpoint; do not change schedule.')
    parser.add_argument('--init',help='Weights-only fine-tuning from same architecture; creates a new run.')
    parser.add_argument('--stop-after-epoch',type=int,default=0,help='Graceful pause; preserves full LR schedule for --resume.')
    parser.add_argument('--max-train-batches',type=int,default=0,help='Smoke test ONLY, recorded in metadata.')
    parser.add_argument('--max-val-images',type=int,default=0,help='Smoke test ONLY, recorded in metadata.')
    parser.add_argument('--cpu-threads',type=int,default=4)
    args=parser.parse_args()
    if args.resume and args.init:parser.error('--resume and --init are mutually exclusive.')
    cfg=load_config(args.config);tc=cfg['train'];dc=cfg['data']
    if args.amp:tc['amp']=args.amp
    if args.run_dir:cfg['run_dir']=args.run_dir
    run=Path(cfg['run_dir']);run.mkdir(parents=True,exist_ok=True)
    if not args.resume and (run/'last.pt').exists():
        raise FileExistsError('Existing run: use --resume or choose a new --run-dir.')
    device=select_device(args.device);amp=select_amp(tc.get('amp','auto'),device)
    if device.type=='cpu':torch.set_num_threads(args.cpu_threads)
    seed=int(tc.get('seed',42));seed_everything(seed,bool(tc.get('deterministic',False)))
    effective,micro=int(tc.get('batch',8)),int(tc.get('microbatch',4))
    if not 1<=micro<=effective:raise ValueError('Require 1 <= microbatch <= effective batch.')
    epochs=int(tc.get('epochs',64))
    if epochs<1:raise ValueError('epochs must be positive.')
    selection_start=int(tc.get('selection_start_epoch',1))
    if not 1<=selection_start<=epochs:raise ValueError('selection_start_epoch must be between 1 and epochs.')
    train=PairedDataset(dc['train_manifest'],dc.get('side',256),dc.get('train_geometry','resize'),True,seed)
    val=PairedDataset(dc['val_manifest'],dc.get('side',256),dc.get('val_geometry','resize'),False,seed)
    if set(r['input'] for r in train.rows)&set(r['input'] for r in val.rows):
        raise ValueError('Train/validation input paths overlap. Run tools.audit_manifests for hash/group checks.')
    if cfg.get('model',{}).get('name')=='legacy' and dc.get('val_geometry','resize')=='native':
        raise ValueError('Legacy evaluation requires fixed divisible-by-4 geometry in this runner.')
    mc=asdict(ModelConfig(**cfg.get('model',{})))
    if mc['name']=='legacy':mc={'name':'legacy'}
    model=build_model(mc).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(tc.get('lr',.001)),
                                weight_decay=float(tc.get('weight_decay',.001)))
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda' and amp=='fp16'))
    start,best,best_epoch=0,-float('inf'),-1
    hashes={k:sha256(dc[k]) for k in ('train_manifest','val_manifest')}
    source_hashes={str(p.relative_to(Path(__file__).parent)):sha256(p) for p in
                   sorted((Path(__file__).parent/'ohr').glob('*.py'))}
    source_hashes['train_minimal.py']=sha256(__file__)
    source_hashes['tools/minimal_loss.py']=sha256(Path(__file__).parent/'tools/minimal_loss.py')
    parent_hash=sha256(args.init) if args.init else None
    if args.init:
        ck=torch.load(args.init,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'],strict=True)
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=True)
        if Path(args.resume).resolve().parent!=run.resolve():
            raise ValueError('Resume into the original run directory; use --init for a new run.')
        parent_hash=ck.get('parent_sha256')
        if ck.get('source_hashes')!=source_hashes:
            raise ValueError('Source code changed since checkpoint; use --init for a new experiment.')
        if ck['model_config']!=mc or ck['manifest_hashes']!=hashes:
            raise ValueError('Resume architecture/manifests differ from checkpoint.')
        oldtc=ck['config']['train']
        for k in ('epochs','seed','batch','lr','min_lr','weight_decay','warmup_epochs','reliability_start','reliability_ramp','selection_start_epoch'):
            if oldtc.get(k)!=tc.get(k):raise ValueError(f'Resume changed {k}; use --init for a new experiment.')
        if ck['config']['loss']!=cfg['loss'] or ck['config']['data']!=dc:
            raise ValueError('Resume changed data/loss config; use --init for a new experiment.')
        model.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler']);start=ck['epoch']+1
        best,best_epoch=ck['best_psnr'],ck['best_epoch']
        torch.set_rng_state(ck['torch_rng'])
        if device.type=='cuda' and ck.get('cuda_rng'):
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
    history=run/'history.csv'
    diagnostics=run/'loss_diagnostics.jsonl'
    if args.resume:
        restore_epoch_records(history, diagnostics, ck, run)
    if start>=epochs:
        write_summary(run, best_epoch, best, start, False)
        return
    metadata={'config':cfg,'model_config':mc,'environment':environment(),'amp_effective':amp,
              'parameters':sum(p.numel() for p in model.parameters()),'manifest_hashes':hashes,
              'source_hashes':source_hashes,'parent_sha256':parent_hash,'train_count':len(train),'validation_count':len(val),
              'checkpoint_selection':'mean validation RGB PSNR after clamp, FP32, no PNG quantization',
              'smoke_max_train_batches':args.max_train_batches,'smoke_max_val_images':args.max_val_images}
    write_json(run/'metadata.json',metadata)
    shutil.copyfile(args.config,run/'input_config.yaml')
    val_loader=DataLoader(val,batch_size=1,shuffle=False,num_workers=0)
    workers=int(tc.get('workers',0))
    history=run/'history.csv';header=['epoch','lr','train_loss','val_psnr_db','train_seconds','val_seconds',
                                    'train_images_s','reliability_strength','q_mean','peak_allocated_mib','peak_reserved_mib']
    if not history.exists():
        with history.open('w',newline='',encoding='utf-8') as f:csv.writer(f).writerow(header)
    for epoch in range(start,epochs):
        train.epoch=epoch
        gen=torch.Generator().manual_seed(seed+epoch)
        loader=DataLoader(train,batch_size=effective,shuffle=True,generator=gen,
                          num_workers=workers,pin_memory=device.type=='cuda',drop_last=False,
                          persistent_workers=False)
        warmup=int(tc.get('warmup_epochs',3));base=float(tc.get('lr',.001));minimum=float(tc.get('min_lr',.00004))
        if epoch<warmup:lr=base*(epoch+1)/max(1,warmup)
        else:
            progress=(epoch-warmup)/max(1,epochs-warmup-1)
            lr=minimum+(base-minimum)*.5*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups:group['lr']=lr
        strength=min(1.,max(0.,(epoch-int(tc.get('reliability_start',3))+1)/max(1,int(tc.get('reliability_ramp',8)))))
        if isinstance(model,OHRSmall):model.set_reliability_strength(strength)
        model.train();total_loss=0.;seen=0;qtotal=0.;qcount=0
        epoch_diag=EpochDiagnostics()
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for step,batch in enumerate(loader):
            if args.max_train_batches and step>=args.max_train_batches:break
            n=batch['input'].shape[0];optimizer.zero_grad(set_to_none=True)
            # Accumulate by sample count, including the final partial batch.
            for k in range(0,n,micro):
                x=batch['input'][k:k+micro].to(device,non_blocking=True)
                t=batch['target'][k:k+micro].to(device,non_blocking=True)
                with autocast(device,amp):y,aux=forward_model(model,x,True)
                with torch.autocast(device_type=device.type,enabled=False):
                    loss,diagnostic=compute_loss(y,t,x,aux,cfg['loss'])
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch={epoch}, batch={step}')
                scale=x.shape[0]/n
                scaler.scale(loss*scale).backward()
                epoch_diag.add(diagnostic, x.shape[0], aux, model.config.gain_limit)
                total_loss+=float(loss.detach())*x.shape[0];seen+=x.shape[0]
                if aux:qtotal+=float(aux['q_mean'].detach().mean())*x.shape[0];qcount+=x.shape[0]
            scaler.unscale_(optimizer)
            gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),float(tc.get('grad_clip',5.)))
            if not torch.isfinite(gradnorm):raise FloatingPointError('Nonfinite gradient; retry FP32 and inspect data.')
            scaler.step(optimizer);scaler.update()
        if device.type=='cuda':torch.cuda.synchronize()
        train_seconds=time.perf_counter()-begin
        peak_a=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None
        peak_r=torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None
        model.eval();psnr=[];vb=time.perf_counter()
        # Selection is ALWAYS FP32, not dependent on BF16 autocast setting.
        with torch.inference_mode():
            for i,batch in enumerate(val_loader):
                if args.max_val_images and i>=args.max_val_images:break
                x,t=batch['input'].to(device),batch['target'].to(device)
                p=forward_model(model,x).float().clamp(0,1)
                mse=(p-t).square().mean().item()
                psnr.append(float('inf') if mse==0 else -10*math.log10(mse))
        if device.type=='cuda':torch.cuda.synchronize()
        val_seconds=time.perf_counter()-vb
        score=sum(psnr)/len(psnr);improved=(epoch+1>=selection_start and score>best)
        if improved:best,best_epoch=score,epoch
        ck={'format_version':1,'model':model.state_dict(),'model_config':mc,'config':cfg,
            'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,
            'best_psnr':best,'best_epoch':best_epoch,'manifest_hashes':hashes,'source_hashes':source_hashes,
            'parent_sha256':parent_hash,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            'smoke_test':bool(args.max_train_batches or args.max_val_images or dc.get('synthetic_smoke_data',False))}
        row=[epoch+1,lr,total_loss/max(seen,1),score,train_seconds,val_seconds,seen/max(train_seconds,1e-9),
             strength,qtotal/max(qcount,1),peak_a,peak_r]
        diag={'epoch':epoch+1, **epoch_diag.result()}
        ck.update(history_row=row, loss_diagnostics=diag)
        atomic_save(ck,run/'last.pt')
        if improved:atomic_save(ck,run/'best.pt')
        append_epoch_records(history,diagnostics,row,diag)
        print(f'Epoch {epoch+1}/{epochs}: loss={row[2]:.5f} valPSNR={score:.4f} '
              f'best={best:.4f}@{best_epoch+1} train={train_seconds:.1f}s q={row[8]:.3f} '
              f'pixel={diag["pixel"]:.5f} SSIMloss={diag["ssim"]:.5f} lambda={diag["lambda_value"]:.4f}',flush=True)
        if args.stop_after_epoch and epoch+1>=args.stop_after_epoch:
            print('Paused at epoch boundary. Resume last.pt with the original config.',flush=True)
            break
    write_summary(run,best_epoch,best,epoch+1,ck['smoke_test'])


if __name__=='__main__':main()

