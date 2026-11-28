from __future__ import annotations
import contextlib
import hashlib
import json
import os
import platform
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from .model import ModelConfig, build_model, OHRSmall


def sha256(path: str | Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def write_json(path: str | Path, value: dict) -> None:
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Infinity is retained explicitly as a JSON string, never invalid numeric JSON.
    def clean(x):
        if isinstance(x,float) and not np.isfinite(x): return str(x)
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        return x
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2),encoding='utf-8')


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding='utf-8') as f: c=yaml.safe_load(f)
    if not isinstance(c,dict): raise ValueError('Config must be a YAML mapping.')
    unknown=set(c)-{'model','data','train','loss','run_dir'}
    if unknown: raise ValueError(f'Unknown config sections: {unknown}')
    ModelConfig(**c.get('model',{}))
    allowed={
        'data':{'train_manifest','val_manifest','side','train_geometry','val_geometry','synthetic_smoke_data'},
        'train':{'seed','epochs','batch','microbatch','workers','amp','lr','min_lr','weight_decay',
                 'warmup_epochs','grad_clip','reliability_start','reliability_ramp','selection_start_epoch','deterministic'},
        'loss':{'name','pixel','ssim','low','edge','wavelet','gamut','smooth','noise_prior'},
    }
    for section,keys in allowed.items():
        unknown=set(c.get(section,{}))-keys
        if unknown:raise ValueError(f'Unknown {section} keys: {unknown}')
    return c


def select_device(name='auto') -> torch.device:
    if name=='auto':name='cuda' if torch.cuda.is_available() else 'cpu'
    device=torch.device(name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable.')
    if device.type=='cuda' and device.index is not None:torch.cuda.set_device(device.index)
    return device


def select_amp(mode: str, device: torch.device) -> str:
    if mode not in ('auto','bf16','fp16','off'): raise ValueError('Invalid AMP mode.')
    if device.type!='cuda':
        if mode in ('bf16','fp16'): raise ValueError('Use --amp off/auto on CPU for this project.')
        return 'off'
    if mode=='auto':return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if mode=='bf16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 not supported; use off or fp16.')
    return mode


def autocast(device: torch.device, mode: str):
    if mode=='off':return contextlib.nullcontext()
    return torch.autocast(device_type=device.type,dtype={'bf16':torch.bfloat16,'fp16':torch.float16}[mode])


def seed_everything(seed: int, deterministic: bool=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cudnn.benchmark=False


def environment() -> dict:
    info={'python':platform.python_version(),'platform':platform.platform(),
          'torch':str(torch.__version__),'torch_cuda_build':torch.version.cuda,
          'cuda_available':torch.cuda.is_available()}
    if torch.cuda.is_available():
        p=torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(gpu=p.name,vram_bytes=p.total_memory,capability=[p.major,p.minor],
                    bf16=torch.cuda.is_bf16_supported(),architectures=torch.cuda.get_arch_list())
    return info


def forward_model(model,x,aux=False):
    if isinstance(model,OHRSmall):return model(x,return_aux=aux)
    y=model(x)
    return (y,{}) if aux else y


def atomic_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    torch.save(value,tmp);os.replace(tmp,path)


def load_checkpoint(path: str | Path, device='cpu', legacy: bool=False):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(ck,dict) or 'model' not in ck:raise ValueError('Invalid checkpoint.')
    cfg=ck.get('model_config')
    if cfg is None:
        if not legacy: raise ValueError('No model_config; pass --legacy for original uploaded checkpoint.')
        cfg={'name':'legacy'}
    model=build_model(cfg)
    model.load_state_dict(ck['model'],strict=True)
    return model.to(device).eval(),ck

