# OHR-Small 完整Python源码与入口配置
本附录是交付项目源文件的逐字文本副本。使用时推荐解压项目，而不是从文档手工重建目录。全部Python源码（含测试）与入口配置如下；36份自动生成的消融配置、原始记录和验证报告见压缩包。
**状态：未在真实水下数据上训练或验证，无Small预训练权重。CPU软件测试通过不等于模型性能已提升。**
完整安装、实验协议与命令见《OHRSmall_操作与实验指南.md》。

## `evaluate.py`
```python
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

```

## `infer.py`
```python
"""Native-size inference; original dimensions are preserved, no tiled seams."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ohr.data import IMAGE_SUFFIXES,read_rgb,to_tensor
from ohr.model import OHRSmall
from ohr.runtime import load_checkpoint,select_device,select_amp,autocast,forward_model,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--amp',default='off',choices=['auto','bf16','fp16','off'])
    p.add_argument('--resize',type=int,default=0,help='0 preserves geometry; >0 forces square images.')
    p.add_argument('--legacy',action='store_true');p.add_argument('--cpu-threads',type=int,default=4)
    a=p.parse_args();device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(a.cpu_threads)
    model,_=load_checkpoint(a.checkpoint,device,a.legacy)
    src,out=Path(a.input).resolve(),Path(a.output).resolve()
    if src==out or (src.is_dir() and src in out.parents):raise ValueError('Output must be outside input tree.')
    if not isinstance(model,OHRSmall) and not a.resize:raise ValueError('Original model: use --resize 256.')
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
            if not torch.isfinite(y).all():raise FloatingPointError(f'Nonfinite output for {source}')
            pix=np.rint(y[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
            dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pix).save(dest)
            print(dest)


if __name__=='__main__':main()

```

## `ohr/__init__.py`
```python
"""OHR-Small research implementation; no pretrained Small weights are included."""
from .model import OHRSmall, ModelConfig, build_model
__version__ = '0.1.0'

```

## `ohr/data.py`
```python
"""Explicit CSV manifests; paired transforms, no automatic test split guessing."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def read_manifest(path: str | Path, require_target: bool = True) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    required = {'id','input'} | ({'target'} if require_target else set())
    if not required.issubset(rows[0]):
        raise ValueError(f'Manifest requires columns {sorted(required)}.')
    ids = set()
    for row in rows:
        if not row['id'] or row['id'] in ids:
            raise ValueError(f'Duplicate/empty id: {row.get("id")}')
        ids.add(row['id'])
        for key in ('input','target'):
            if row.get(key):
                q = Path(row[key]); q = q if q.is_absolute() else path.parent/q
                if not q.is_file():
                    raise FileNotFoundError(q)
                row[key] = str(q.resolve())
            elif key == 'target' and require_target:
                raise ValueError(f'Missing target for {row["id"]}')
    return rows


def read_rgb(path: str | Path, exif: bool = True) -> Image.Image:
    with Image.open(path) as image:
        return (ImageOps.exif_transpose(image) if exif else image).convert('RGB')


def to_tensor(image: Image.Image) -> torch.Tensor:
    a = np.array(image,dtype=np.float32,copy=True)/255.0
    return torch.from_numpy(a).permute(2,0,1).contiguous()


class PairedDataset(Dataset):
    def __init__(self, manifest: str, side: int = 256, geometry: str = 'resize',
                 training: bool = False, seed: int = 42):
        self.rows = read_manifest(manifest,True)
        if geometry not in ('resize','crop','native') or side < 16:
            raise ValueError('Invalid geometry or side (<16).')
        if geometry == 'native' and training:
            raise ValueError('Use fixed crop/resize for training batches.')
        self.side, self.geometry = side, geometry
        self.training, self.seed, self.epoch = training, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        raw, target = read_rgb(row['input']), read_rgb(row['target'])
        if raw.size != target.size:
            raise ValueError(f'Paired geometry mismatch for {row["id"]}: {raw.size} != {target.size}')
        rng = np.random.default_rng(self.seed+self.epoch*1000003+index)
        if self.geometry == 'resize':
            raw, target = [v.resize((self.side,self.side),Image.Resampling.BILINEAR) for v in (raw,target)]
        elif self.geometry == 'crop':
            w,h = raw.size
            factor = max(1.0,self.side/min(w,h))
            size = (max(self.side,round(w*factor)),max(self.side,round(h*factor)))
            raw,target = [v.resize(size,Image.Resampling.BILINEAR) for v in (raw,target)]
            w,h = size
            left = int(rng.integers(w-self.side+1)) if self.training else (w-self.side)//2
            top = int(rng.integers(h-self.side+1)) if self.training else (h-self.side)//2
            box = (left,top,left+self.side,top+self.side)
            raw,target = raw.crop(box),target.crop(box)
        if self.training and rng.random() < 0.5:
            raw,target = ImageOps.mirror(raw),ImageOps.mirror(target)
        return {'input':to_tensor(raw),'target':to_tensor(target),'id':row['id']}

```

## `ohr/legacy_loss.py`
```python
"""Structure-supervised objective used to train the archived multiband model."""

import torch
from torch.nn import functional as F


def local_ssim(prediction, target):
    pred_mean = F.avg_pool2d(prediction, 5, stride=1)
    target_mean = F.avg_pool2d(target, 5, stride=1)
    pred_var = (F.avg_pool2d(prediction.square(), 5, stride=1) - pred_mean.square()).clamp_min(0)
    target_var = (F.avg_pool2d(target.square(), 5, stride=1) - target_mean.square()).clamp_min(0)
    covariance = F.avg_pool2d(prediction * target, 5, stride=1) - pred_mean * target_mean
    numerator = (2 * pred_mean * target_mean + .0001) * (2 * covariance + .0009)
    denominator = (pred_mean.square() + target_mean.square() + .0001) * (pred_var + target_var + .0009)
    return (numerator / denominator).mean()


def training_loss(prediction, target, raw):
    error = prediction - target
    pixel_loss = (error.square().mean((1, 2, 3)) + .0001).log().mean() + 2 * error.abs().mean()
    base = pixel_loss + .8 * (1 - local_ssim(prediction.clamp(0, 1), target))

    weights = prediction.new_tensor([.2126, .7152, .0722])[None, :, None, None]
    luma = [(tensor * weights).sum(1) for tensor in (prediction, target, raw)]
    edge_losses = []
    for dim in (-1, -2):
        pred_edge, target_edge, raw_edge = [value.diff(dim=dim) for value in luma]
        trusted = (target_edge * raw_edge > 0) & (raw_edge.abs() >= .035) & (target_edge.abs() >= .035)
        reference = torch.minimum(target_edge.abs(), raw_edge.abs())
        violation = (reference - pred_edge * target_edge.sign()).clamp_min(0)
        edge_losses.append((violation * trusted).sum() / trusted.sum().clamp_min(1))
    return base + 2 * sum(edge_losses)

```

## `ohr/legacy_model.py`
```python
"""Portable multiband underwater image enhancer.

Input: NCHW RGB float tensor in [0, 1], with both dimensions divisible by 4
and at least 8. The archived training and evaluation use 256 x 256.
Clamp the output to [0, 1] for display.
"""

import torch
from torch import nn
from torch.nn import functional as F

INPUT_SIDE = 256
TILE = 4
WIDTH = 64
STRIDES = (2, 4, 8)
MAX_GAIN = 0.75


def resize(features, size):
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class ConvBlock(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.depth = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.mix = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x):
        return x + self.mix(F.silu(self.norm(self.depth(x))))


class _PhaseBackbone(nn.Module):
    """Packed-grid backbone with the original seeded initialization."""

    def __init__(self):
        super().__init__()
        phases = 3 * TILE ** 2
        self.stem = nn.Conv2d(phases + 3, WIDTH, 3, padding=1)
        self.local = nn.Sequential(ConvBlock(WIDTH), ConvBlock(WIDTH, 2), ConvBlock(WIDTH))
        self.down = nn.Conv2d(WIDTH, WIDTH, 3, stride=2, padding=1)
        self.context = nn.Sequential(ConvBlock(WIDTH), ConvBlock(WIDTH, 2), ConvBlock(WIDTH, 4), ConvBlock(WIDTH))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(WIDTH, WIDTH, 1), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(2 * WIDTH, WIDTH, 1), nn.SiLU(), nn.Conv2d(WIDTH, phases + 3, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image):
        color, detail = self.corrections(image)
        return image + color + detail


class MultibandEnhancer(_PhaseBackbone):
    """Use one color field and three image-conditioned cross-channel detail matrices."""

    def __init__(self):
        super().__init__()
        # The original phase head is initialized first to preserve the RNG sequence.
        head = self.head[-1]
        self.head[-1] = nn.Conv2d(head.in_channels, 3 + 9 * len(STRIDES), 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def corrections(self, image):
        packed = F.pixel_unshuffle(image, TILE)
        tile_mean = packed.unflatten(1, (3, TILE ** 2)).mean(dim=2)
        scene = tile_mean.mean(dim=(-2, -1), keepdim=True).expand_as(tile_mean)
        local = self.local(self.stem(torch.cat((2 * packed - 1, 2 * scene - 1), dim=1)))
        context = self.context(self.down(local))
        context = context + self.summary(context)
        coarse = self.head(torch.cat((local, resize(context, local.shape[-2:])), dim=1)).float()
        size = image.shape[-2:]
        color = resize(coarse[:, :3], size)
        detail = torch.zeros_like(image)
        fine = image
        for stride, weights in zip(STRIDES, coarse[:, 3:].split(9, dim=1)):
            blur = resize(F.avg_pool2d(image, stride), size)
            band = fine - blur
            matrix = (MAX_GAIN * resize(weights, size).tanh()).unflatten(1, (3, 3))
            detail = detail + (matrix * band[:, None]).sum(dim=2)
            fine = blur
        return color, detail

```

## `ohr/losses.py`
```python
"""FP32 losses; all image losses average per sample for correct accumulation."""
from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import functional as F
from .wavelet import pad_to_multiple, decompose
from .legacy_loss import training_loss as legacy_training_loss


def robust(x: Tensor, eps: float = 1e-3) -> Tensor:
    return (x.square()+eps*eps).sqrt()-eps


def ssim_box5_per_image(x: Tensor, y: Tensor) -> Tensor:
    mx,my = F.avg_pool2d(x,5,1),F.avg_pool2d(y,5,1)
    vx = (F.avg_pool2d(x.square(),5,1)-mx.square()).clamp_min(0)
    vy = (F.avg_pool2d(y.square(),5,1)-my.square()).clamp_min(0)
    cov = F.avg_pool2d(x*y,5,1)-mx*my
    value = (2*mx*my+1e-4)*(2*cov+9e-4)/((mx.square()+my.square()+1e-4)*(vx+vy+9e-4))
    return value.mean((1,2,3))


def total_variation(x: Tensor) -> Tensor:
    terms = []
    if x.shape[-1] > 1: terms.append(x.diff(dim=-1).abs().mean())
    if x.shape[-2] > 1: terms.append(x.diff(dim=-2).abs().mean())
    return sum(terms) if terms else x.mean()*0


def compute_loss(pred: Tensor, target: Tensor, raw: Tensor,
                 aux: dict | None, config: dict) -> tuple[Tensor, dict]:
    pred,target,raw = pred.float(),target.float(),raw.float()
    if config.get('name','proposed') == 'legacy':
        # Call the unmodified user loss per image, so microbatch grouping cannot
        # change its trusted-edge normalization. This aggregation is explicit.
        loss = torch.stack([legacy_training_loss(p[None],t[None],r[None])
                            for p,t,r in zip(pred,target,raw)]).mean()
        return loss, {'legacy':float(loss.detach())}
    if config.get('name','proposed') != 'proposed':
        raise ValueError('Unknown loss.')
    pixel = robust(pred-target).mean()
    structural = 1-ssim_box5_per_image(pred.clamp(0,1),target).mean()
    low = robust(F.avg_pool2d(pred,8)-F.avg_pool2d(target,8)).mean()
    weights = pred.new_tensor([.2126,.7152,.0722])[None,:,None,None]
    yp,yt = (pred*weights).sum(1),(target*weights).sum(1)
    edge = pred.new_zeros(())
    for dim in (-1,-2):
        gp,gt = yp.diff(dim=dim),yt.diff(dim=dim)
        trust = (.1+.9*gt.abs()/(gt.abs()+.02)).detach()
        edge = edge+(trust*robust(gp-gt)).mean()
    pp,_ = pad_to_multiple(pred); tt,_ = pad_to_multiple(target)
    _,pd = decompose(pp);_,td = decompose(tt)
    wavelet = sum(robust((a-b)/(2**(i+1))).mean() for i,(a,b) in enumerate(zip(pd,td)))/3
    gamut = (F.relu(-pred)+F.relu(pred-1)).mean()
    smooth = pred.new_zeros(()); proxy = pred.new_zeros(())
    if aux:
        smooth = total_variation(aux['log_gain'])+total_variation(aux['offset'])
        proxy = aux['log_noise_scale'].square().mean()
    terms = {'pixel':pixel,'ssim':structural,'low':low,'edge':edge,
             'wavelet':wavelet,'gamut':gamut,'smooth':smooth,'noise_prior':proxy}
    defaults = {'pixel':1.,'ssim':.2,'low':.3,'edge':.15,'wavelet':.05,
                'gamut':.02,'smooth':.001,'noise_prior':.001}
    loss = sum(float(config.get(k,v))*terms[k] for k,v in defaults.items())
    return loss,{k:float(v.detach()) for k,v in terms.items()}

```

## `ohr/metrics.py`
```python
"""Explicit protocols: no claim of equivalence to missing historical scripts."""
from __future__ import annotations
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity
import torch
from .losses import ssim_box5_per_image


def paired_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str,float]:
    p,t = np.asarray(pred,dtype=np.float64),np.asarray(target,dtype=np.float64)
    if p.shape != t.shape or p.ndim != 3 or p.shape[2] != 3 or min(p.shape[:2]) < 11:
        raise ValueError('Metrics require matching HWC RGB images with H,W >=11.')
    mse = float(np.square(p-t).mean())
    # Identical images are reported as inf, not replaced by an arbitrary 100 dB.
    psnr = float('inf') if mse == 0 else float(-10*np.log10(mse))
    ssim = structural_similarity(p,t,data_range=1,channel_axis=-1,
                                  gaussian_weights=True,sigma=1.5,
                                  use_sample_covariance=False,win_size=11)
    pt = torch.from_numpy(p.astype(np.float32)).permute(2,0,1)[None]
    tt = torch.from_numpy(t.astype(np.float32)).permute(2,0,1)[None]
    legacy_ssim = ssim_box5_per_image(pt,tt).item()
    de = deltaE_ciede2000(rgb2lab(p),rgb2lab(t)).mean()
    return {'psnr_db':psnr,'mse_01':mse,'ssim_gaussian11':float(ssim),
            'ssim_box5':legacy_ssim,'deltae00':float(de)}


def no_reference_metrics(image: np.ndarray) -> dict[str,float]:
    """UCIQE-LabUnit-v1 and gray entropy; NOT asserted identical to old Excel.

    Lab: L/100,a/128,b/128. chroma=sqrt(a²+b²), saturation=c/sqrt(c²+L²).
    Contrast = percentile99(L)-percentile1(L). This normalization is fixed.
    These scores are descriptive, NOT quality guarantees or training objectives.
    """
    rgb = np.asarray(image,dtype=np.float64).clip(0,1)
    lab = rgb2lab(rgb)
    lum,a,b = lab[...,0]/100,lab[...,1]/128,lab[...,2]/128
    chroma = np.sqrt(a*a+b*b)
    saturation = chroma/np.sqrt(chroma*chroma+lum*lum+1e-12)
    contrast = np.percentile(lum,99)-np.percentile(lum,1)
    score = .4680*chroma.std()+.2745*contrast+.2576*saturation.mean()
    gray = np.rint((rgb*np.array([.2126,.7152,.0722])).sum(-1)*255).astype(np.uint8)
    p = np.bincount(gray.ravel(),minlength=256).astype(np.float64); p /= p.sum(); p=p[p>0]
    return {'uciqe_lab_unit_v1':float(score),'entropy_gray256':float(-(p*np.log2(p)).sum()),
            'clipped_fraction':float(((rgb<=0)|(rgb>=1)).any(-1).mean())}

```

## `ohr/model.py`
```python
"""Optics-inspired Haar Reliability Small (OHR-Small), an unvalidated proposal.

The gain/offset/noise fields are learned PROXIES in RGB, not calibrated depth,
transmission, backscatter or physical noise. Haar + affine alone is not novel.
Input: RGB float NCHW [0,1]. Output: unconstrained RGB; clamp only for metrics.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .wavelet import pad_to_multiple, decompose, reconstruct


def resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


@dataclass
class ModelConfig:
    name: str = 'ohr_small'
    width: int = 80
    expansion: int = 2
    levels: int = 3
    coefficient_side: int = 256
    gain_limit: float = 4.0
    offset_limit: float = 0.5
    matrix_row_bound: float = 0.5
    q_floor: float = 0.10
    use_affine: bool = True
    use_reliability: bool = True
    use_cross_channel: bool = True
    use_gain_condition: bool = True
    use_noise_adaptation: bool = True

    def __post_init__(self):
        if self.width % 8 or self.width < 16:
            raise ValueError('width must be >=16 and divisible by 8.')
        if self.levels != 3:
            raise ValueError('This implementation is validated for exactly 3 levels.')
        if self.coefficient_side < 32 or self.coefficient_side % 8:
            raise ValueError('coefficient_side must be a multiple of 8 >=32.')
        if self.expansion < 1 or self.gain_limit <= 1 or not 0 <= self.q_floor < 1:
            raise ValueError('Invalid expansion, gain_limit or q_floor.')
        if self.offset_limit <= 0 or self.matrix_row_bound <= 0:
            raise ValueError('offset_limit and matrix_row_bound must be positive.')


class Block(nn.Module):
    def __init__(self, width: int, expansion: int, dilation: int):
        super().__init__()
        self.depth = nn.Conv2d(width, width, 3, padding=dilation,
                               dilation=dilation, groups=width)
        self.norm = nn.GroupNorm(8, width)
        self.expand = nn.Conv2d(width, width*expansion, 1)
        self.project = nn.Conv2d(width*expansion, width, 1)
        self.scale = nn.Parameter(torch.full((1,width,1,1), 0.1))

    def forward(self, x: Tensor) -> Tensor:
        z = F.silu(self.norm(self.depth(x)))
        return x + self.scale * self.project(F.silu(self.expand(z)))


class OHRSmall(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config; w = c.width
        self.stem = nn.Conv2d(51, w, 3, padding=1)
        self.local = nn.Sequential(*(Block(w,c.expansion,d) for d in [1,2,1]))
        self.down = nn.Conv2d(w,w,3,stride=2,padding=1)
        self.context = nn.Sequential(*(Block(w,c.expansion,d) for d in [1,2,4,1]))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(w,w,1), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv2d(2*w,w,1), nn.SiLU())
        self.color = nn.Conv2d(w,6,1)
        self.noise = nn.Conv2d(w,3,1)
        # Shared across levels. Features + log gain(3)+offset(3)+log noise(3)+scale(1).
        self.band_head = nn.Sequential(nn.Conv2d(w+10,32,1), nn.SiLU(),
                                       nn.Conv2d(32,32,3,padding=1,groups=32), nn.SiLU(),
                                       nn.Conv2d(32,36,1))
        for layer in (self.color, self.noise, self.band_head[-1]):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        # Persisted in the checkpoint. Trainer ramps from 0 to 1, no hidden schedule.
        self.register_buffer('reliability_strength', torch.tensor(0.0))

    def set_reliability_strength(self, value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError('Reliability strength must be within [0,1].')
        self.reliability_strength.fill_(value)

    def _features(self, image: Tensor) -> Tensor:
        c = self.config; h,w = image.shape[-2:]
        factor = min(1.0, c.coefficient_side/max(h,w))
        if factor < 1:
            nh,nw = max(8, round(h*factor/8)*8), max(8, round(w*factor/8)*8)
            small = F.interpolate(image,size=(nh,nw),mode='bilinear',
                                  align_corners=False,antialias=True)
        else:
            small = image
        packed = F.pixel_unshuffle(small,4)
        mean = small.mean((-2,-1),keepdim=True).expand(-1,-1,*packed.shape[-2:])
        local = self.local(self.stem(torch.cat((2*packed-1,2*mean-1),1)))
        context = self.context(self.down(local))
        context = context + self.summary(context)
        return self.fuse(torch.cat((local,resize(context,local.shape[-2:])),1))

    def forward(self, image: Tensor, return_aux: bool = False):
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError('Expected floating point NCHW RGB in [0,1].')
        image, original_size = pad_to_multiple(image,8)
        # Learned convolutions respect the outer AMP context.
        feature = self._features(image)
        color = self.color(feature).float()
        log_gain = math.log(self.config.gain_limit)*color[:,:3].tanh()
        if not self.config.use_affine:
            log_gain = log_gain*0  # Keep capacity identical for controlled ablation.
        offset = self.config.offset_limit*color[:,3:].tanh()
        log_noise_scale = math.log(4.0)*self.noise(feature).float().tanh()
        if not self.config.use_noise_adaptation:
            log_noise_scale = log_noise_scale*0
        condition = log_gain if self.config.use_gain_condition else log_gain*0
        fields = []
        for level in range(3):
            scale = feature.new_full((image.shape[0],1,*feature.shape[-2:]), level/2)
            conditioning = torch.cat((condition,offset,log_noise_scale),1).to(feature.dtype)
            fields.append(self.band_head(torch.cat((feature,conditioning,scale),1)).float())
        # DWT, statistics, bounded coefficients and IWT are always evaluated in FP32.
        with torch.autocast(device_type=image.device.type, enabled=False):
            image = image.float()
            low, details = decompose(image,3)
            hh = details[0][:,:,2].detach().flatten(2)
            med = hh.median(dim=2,keepdim=True).values
            # Robust GLOBAL per-channel noise proxy, not an unbiased noise estimator
            # for textured or heteroscedastic real underwater photographs.
            sigma_ref = ((hh-med).abs().median(dim=2).values/0.67448975).clamp(0.002,0.10)
            restored, q_means = [], []
            for detail, field in zip(details,fields):
                b,c,_,h,w = detail.shape
                p = resize(field,(h,w))
                matrices = (self.config.matrix_row_bound/3)*p[:,:27].reshape(b,3,3,3,h,w).tanh()
                # [B, orientation, output RGB, input RGB, H, W]
                if not self.config.use_cross_channel:
                    eye = torch.eye(3,device=image.device)[None,None,:,:,None,None]
                    matrices = matrices*eye*3  # same 0.5 row-L1 budget for diagonal-only control
                band = detail.permute(0,2,1,3,4)  # B,orientation,RGB,H,W
                rho = 2*p[:,27:].reshape(b,3,3,h,w).tanh()
                sigma = sigma_ref[:,:,None,None]*resize(log_noise_scale,(h,w)).exp()
                noise_var = sigma.square()[:,None]  # same units as orthonormal Haar coefficients
                energy = F.avg_pool2d(band.reshape(b,9,h,w).square(),3,1,1,
                                      count_include_pad=False).reshape(b,3,3,h,w)
                signal = (energy-noise_var).clamp_min(0)
                score = torch.log(signal+1e-8)-torch.log(noise_var+1e-8)+rho
                q = self.config.q_floor+(1-self.config.q_floor)*torch.sigmoid(score)
                if self.config.use_reliability:
                    q = 1-self.reliability_strength*(1-q)
                else:
                    q = torch.ones_like(q)
                # Suppress coefficients BEFORE cross-channel mixing. No full-image
                # identity bypass is added afterwards, so noise is not reintroduced.
                reliable = q*band
                change = (matrices*reliable[:,:,None]).sum(dim=3)
                restored.append((reliable+change).permute(0,2,1,3,4))
                q_means.append(q.mean((1,2,3,4)))
            reconstructed = reconstruct(low,restored)
            # Apply affine field AFTER exact IWT; no false commutation assumption.
            output = resize(log_gain,image.shape[-2:]).exp()*reconstructed+resize(offset,image.shape[-2:])
            output = output[...,:original_size[0],:original_size[1]]
        if not return_aux:
            return output
        return output, {'log_gain':log_gain,'offset':offset,'log_noise_scale':log_noise_scale,
                        'q_mean':torch.stack(q_means,1),'sigma_ref':sigma_ref}


def build_model(config: dict | ModelConfig | None = None) -> nn.Module:
    c = config if isinstance(config,ModelConfig) else ModelConfig(**(config or {}))
    if c.name == 'legacy':
        from .legacy_model import MultibandEnhancer
        return MultibandEnhancer()
    if c.name != 'ohr_small':
        raise ValueError(f'Unknown model: {c.name}')
    return OHRSmall(c)

```

## `ohr/runtime.py`
```python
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

```

## `ohr/wavelet.py`
```python
"""Orthonormal 2D Haar, critical sampling, fixed convention and exact inverse.

For a 2x2 block [[a,b],[c,d]], output is:
LL=(a+b+c+d)/2, LH=(-a-b+c+d)/2,
HL=(-a+b-c+d)/2, HH=(a-b-c+d)/2.
LH changes along rows; HL changes along columns. Details shape B,C,3,H/2,W/2.
Do not compare sign conventions with another library without checking them.
"""
from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import functional as F


def pad_to_multiple(x: Tensor, multiple: int = 8) -> tuple[Tensor, tuple[int, int]]:
    if x.ndim != 4 or min(x.shape[-2:]) < 8:
        raise ValueError('Expected NCHW input with H,W >= 8.')
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    # Right/bottom reflection, preserving the original coordinate origin.
    return F.pad(x, (0, pw, 0, ph), mode='reflect') if ph or pw else x, (h, w)


def haar_dwt(x: Tensor) -> tuple[Tensor, Tensor]:
    if x.ndim != 4 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError('Haar DWT expects NCHW with even H,W.')
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    low = (a+b+c+d)*0.5
    detail = torch.stack(((-a-b+c+d)*0.5, (-a+b-c+d)*0.5,
                          (a-b-c+d)*0.5), dim=2)
    return low, detail


def haar_iwt(low: Tensor, detail: Tensor) -> Tensor:
    if detail.shape != (low.shape[0], low.shape[1], 3, *low.shape[-2:]):
        raise ValueError('Invalid Haar detail shape.')
    lh, hl, hh = detail.unbind(2)
    a, b = (low-lh-hl+hh)*0.5, (low-lh+hl-hh)*0.5
    c, d = (low+lh-hl-hh)*0.5, (low+lh+hl+hh)*0.5
    top = torch.stack((a,b), -1).flatten(-2)
    bottom = torch.stack((c,d), -1).flatten(-2)
    return torch.stack((top,bottom), -2).flatten(-3,-2)


def decompose(x: Tensor, levels: int = 3) -> tuple[Tensor, list[Tensor]]:
    details = []
    for _ in range(levels):
        x, d = haar_dwt(x)
        details.append(d)
    return x, details


def reconstruct(low: Tensor, details: list[Tensor]) -> Tensor:
    for detail in reversed(details):
        low = haar_iwt(low, detail)
    return low

```

## `tests/test_core.py`
```python
import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from ohr.model import OHRSmall,ModelConfig,build_model
from ohr.wavelet import haar_dwt,haar_iwt,decompose,reconstruct,pad_to_multiple
from ohr.losses import compute_loss
from ohr.metrics import paired_metrics,no_reference_metrics
from ohr.runtime import atomic_save,load_checkpoint

torch.set_num_threads(2)

@pytest.mark.parametrize('shape',[(1,3,32,48),(2,3,64,64),(1,3,8,8)])
def test_haar_round_trip_and_energy(shape):
    torch.manual_seed(4);x=torch.randn(shape,dtype=torch.float64)
    low,detail=decompose(x)
    torch.testing.assert_close(reconstruct(low,detail),x,atol=2e-14,rtol=2e-14)
    energy=low.square().sum()+sum(d.square().sum() for d in detail)
    torch.testing.assert_close(energy,x.square().sum(),atol=1e-10,rtol=1e-12)


def test_sign_convention():
    x=torch.tensor([[[[1.,2.],[3.,4.]]]])
    low,d=haar_dwt(x)
    torch.testing.assert_close(low,torch.tensor([[[[5.]]]]))
    torch.testing.assert_close(d.flatten(),torch.tensor([2.,1.,0.]))
    torch.testing.assert_close(haar_iwt(low,d),x)


def test_haar_gradient():
    x=torch.randn(1,1,4,4,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda z:haar_iwt(*haar_dwt(z)),(x,),eps=1e-6,atol=1e-5)


@pytest.mark.parametrize('shape',[(1,3,32,48),(1,3,33,47),(1,3,8,9),(1,3,256,256),(1,3,280,320)])
def test_initial_identity_and_shape(shape):
    model=OHRSmall().eval();x=torch.rand(shape)
    with torch.inference_mode():y=model(x)
    assert y.shape==x.shape
    torch.testing.assert_close(y,x,rtol=0,atol=6e-7)


def test_parameter_count():
    assert sum(p.numel() for p in OHRSmall().parameters())==307149
    assert sum(p.numel() for p in build_model({'name':'legacy'}).parameters())==115230


def test_reliability_is_not_bypassed():
    torch.manual_seed(1);model=OHRSmall().eval();model.set_reliability_strength(1.)
    x=(.4+.03*torch.randn(1,3,64,64)).clamp(0,1)
    with torch.inference_mode():y,aux=model(x,True)
    lx,dx=decompose(x);ly,dy=decompose(y)
    assert sum(d.square().sum() for d in dy)<sum(d.square().sum() for d in dx)
    torch.testing.assert_close(lx,ly,atol=2e-6,rtol=2e-6)
    assert torch.all((aux['q_mean']>=.1)&(aux['q_mean']<=1.))
    assert (y-x).abs().max()>.001


def test_gate_ablation_identity():
    model=OHRSmall(ModelConfig(use_reliability=False)).eval();model.set_reliability_strength(1)
    x=torch.rand(1,3,32,32)
    with torch.inference_mode():y=model(x)
    torch.testing.assert_close(y,x,rtol=0,atol=5e-7)


def test_bounds_and_gradients():
    model=OHRSmall();model.set_reliability_strength(1)
    x=torch.rand(2,3,32,40);target=torch.rand_like(x)
    y,aux=model(x,True);loss,parts=compute_loss(y,target,x,aux,{'name':'proposed'})
    assert torch.isfinite(loss);loss.backward()
    for p in model.parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    assert model.color.weight.grad.abs().sum()>0
    assert model.noise.weight.grad.abs().sum()>0
    assert model.band_head[-1].weight.grad.abs().sum()>0
    assert aux['log_gain'].exp().max()<=4
    assert aux['log_gain'].exp().min()>=.25


def test_accumulation_equivalence():
    torch.manual_seed(3);a=OHRSmall();a.set_reliability_strength(.5);b=copy.deepcopy(a)
    x=torch.rand(3,3,24,32);target=torch.rand_like(x)
    y,aux=a(x,True);loss,_=compute_loss(y,target,x,aux,{});loss.backward()
    for start in [0,2]:
        xx,tt=x[start:start+2],target[start:start+2]
        yy,aa=b(xx,True);ll,_=compute_loss(yy,tt,xx,aa,{})
        (ll*(len(xx)/len(x))).backward()
    for pa,pb in zip(a.parameters(),b.parameters()):
        if pa.grad is not None:torch.testing.assert_close(pa.grad,pb.grad,rtol=2e-4,atol=3e-6)


def test_checkpoint_round_trip(tmp_path):
    model=OHRSmall().eval();model.set_reliability_strength(.7)
    from dataclasses import asdict
    path=tmp_path/'test.pt'
    atomic_save({'model':model.state_dict(),'model_config':asdict(model.config)},path)
    restored,_=load_checkpoint(path)
    x=torch.rand(1,3,32,32)
    with torch.inference_mode():torch.testing.assert_close(restored(x),model(x),rtol=0,atol=0)


def test_metrics_identical():
    x=np.random.default_rng(1).random((32,32,3)).astype(np.float32)
    r=paired_metrics(x,x)
    assert np.isinf(r['psnr_db'])
    assert abs(r['ssim_gaussian11']-1)<1e-10
    assert abs(r['deltae00'])<1e-10
    nr=no_reference_metrics(x)
    assert all(np.isfinite(v) for v in nr.values())


@pytest.mark.parametrize('kwargs',[{'width':81},{'levels':2},{'coefficient_side':255},{'q_floor':1.}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):ModelConfig(**kwargs)


def test_odd_native_backward():
    m=OHRSmall();m.set_reliability_strength(.5)
    x=torch.rand(1,3,31,45);t=torch.rand_like(x)
    y,aux=m(x,True);loss,_=compute_loss(y,t,x,aux,{});loss.backward()
    assert torch.isfinite(loss)

```

## `tests/test_data.py`
```python
import csv
import numpy as np
import pytest
from PIL import Image
from ohr.data import PairedDataset,read_manifest


def make_pair(tmp_path):
    a=(np.random.default_rng(3).random((40,48,3))*255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path/'a.png');Image.fromarray(a).save(tmp_path/'b.png')
    path=tmp_path/'pairs.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','input','target','group']);w.writerow(['a','a.png','b.png','scene1'])
    return path


@pytest.mark.parametrize('geometry',['resize','crop','native'])
def test_paired_alignment(tmp_path,geometry):
    path=make_pair(tmp_path);dataset=PairedDataset(str(path),32,geometry,geometry!='native')
    result=dataset[0]
    assert (result['input']==result['target']).all()


def test_duplicate_id(tmp_path):
    path=make_pair(tmp_path)
    with path.open('a') as f:f.write('a,a.png,b.png,scene1\n')
    with pytest.raises(ValueError):read_manifest(path)


def test_deterministic_augmentation(tmp_path):
    path=make_pair(tmp_path);d=PairedDataset(str(path),32,'crop',True,seed=9);d.epoch=12
    assert (d[0]['input']==d[0]['input']).all()

```

## `tests/test_keypoints.py`
```python
import numpy as np
import pytest
cv2=pytest.importorskip('cv2')
from tools.keypoints import feature_metrics

@pytest.mark.parametrize('detector',['orb','sift'])
def test_identical_views(detector):
    x=np.random.default_rng(23).integers(0,256,(256,256,3),dtype=np.uint8)
    valid=np.ones((256,256),np.uint8)*255
    result=feature_metrics(x,x,np.eye(3),valid,detector,nfeatures=600)
    assert result['correct_matches']>30
    assert result['match_precision']==1.
    assert result['repeatability']>.99
    assert result['homography_corner_error_px']<1e-3

```

## `tools/__init__.py`
```python
"""Run helpers with python -m tools.NAME from the project root."""

```

## `tools/audit_manifests.py`
```python
"""Detect cross-split path, group, id and exact input-file duplicate leakage."""
from __future__ import annotations
import argparse
from pathlib import Path
from ohr.data import read_manifest,read_rgb
from ohr.runtime import sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifests',nargs='+');p.add_argument('--output',default='reports/data_audit.json')
    a=p.parse_args();known={k:{} for k in ('id','input','hash','target','target_hash','group')};issues=[];counts={};empty_groups=0
    for path in a.manifests:
        label=str(Path(path).resolve());rows=read_manifest(path,True);counts[label]=len(rows)
        for r in rows:
            im,t=read_rgb(r['input']),read_rgb(r['target'])
            if im.size!=t.size:issues.append(f'Paired size mismatch {r["id"]}: {im.size}/{t.size}')
            keys={'id':r['id'],'input':r['input'],'hash':sha256(r['input']),'target':r['target'],'target_hash':sha256(r['target']),'group':r.get('group','')}
            if not keys['group']:empty_groups+=1
            for kind,key in keys.items():
                if not key:continue
                prev=known[kind].get(key)
                if prev and prev!=label:issues.append(f'{kind} leakage: {key} between {prev} and {label}')
                known[kind][key]=label
    report={'counts':counts,'issues':sorted(set(issues)),'missing_group_rows':empty_groups,
            'limitations':'Hashes detect exact files, not near-duplicate frames; manually audit scenes/videos and target provenance.'}
    write_json(a.output,report);print(report)
    if issues:raise SystemExit(2)


if __name__=='__main__':main()

```

## `tools/benchmark.py`
```python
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

```

## `tools/check_environment.py`
```python
from __future__ import annotations
import argparse
import torch
from ohr.model import OHRSmall
from ohr.runtime import environment,select_device,select_amp,autocast,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/environment.json')
    p.add_argument('--device',default='auto');a=p.parse_args()
    device=select_device(a.device);amp=select_amp('auto',device);torch.set_num_threads(2)
    report=environment();m=OHRSmall().to(device);m.set_reliability_strength(1.)
    x=torch.rand(1,3,64,64,device=device)
    with autocast(device,amp):y=m(x)
    loss=(y-x).square().mean();loss.backward()
    if device.type=='cuda':torch.cuda.synchronize()
    report.update(actual_device=str(device),amp_tested=amp,forward_backward_finite=bool(torch.isfinite(y).all()),
                  parameters=sum(p.numel() for p in m.parameters()))
    write_json(a.output,report);print(report)


if __name__=='__main__':main()

```

## `tools/compare_results.py`
```python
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

```

## `tools/detection.py`
```python
"""Optional Ultralytics adapter. Provide YOUR underwater detector and labels.

Protocol F: same fixed checkpoint, raw test vs enhanced test.
Protocol R: retrain raw/enhanced detectors with identical initialization/settings.
Not enhancer-detector joint training. Optional dependency is not CPU-smoke tested.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from ohr.runtime import write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['train','val'],required=True)
    p.add_argument('--model',required=True,help='Existing local .pt checkpoint; no implicit model download.')
    p.add_argument('--data',required=True);p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--imgsz',type=int,default=640);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='0');p.add_argument('--workers',type=int,default=0)
    p.add_argument('--project',default='runs/detection');p.add_argument('--name',required=True)
    a=p.parse_args()
    if not Path(a.model).is_file():raise FileNotFoundError('Supply a local detector checkpoint.')
    import ultralytics
    from ultralytics import YOLO
    model=YOLO(a.model)
    common=dict(data=a.data,imgsz=a.imgsz,batch=a.batch,device=a.device,workers=a.workers,
                project=a.project,name=a.name,exist_ok=False)
    if a.mode=='val':
        results=model.val(**common,split=a.split,conf=.001,iou=.7,half=False,save_json=True,plots=False)
    else:
        results=model.train(**common,epochs=a.epochs,seed=a.seed,deterministic=True,amp=True,
                            pretrained=True,patience=0,val=True,split='val')
    values={k:float(v) for k,v in getattr(results,'results_dict',{}).items()}
    # Use Ultralytics' resolved output directory (it may choose a numbered suffix).
    save_dir=Path(getattr(results,'save_dir',Path(a.project)/a.name))
    write_json(save_dir/'adapter_protocol.json',{'arguments':vars(a),'metrics':values,
              'ultralytics_version':ultralytics.__version__,'input_weights_sha256':sha256(a.model),
              'data_yaml_sha256':sha256(a.data),'scope':'separate detector train/validation, not joint enhancer training'})
    print(values)


if __name__=='__main__':main()

```

## `tools/export_yolo.py`
```python
"""Export enhanced YOLO images while preserving pixel geometry and label paths.

Input layout: root/images/{train,val,test}/... and root/labels/{train,val,test}/...
No EXIF transpose and no resize: label coordinates remain in stored pixel space.
"""
from __future__ import annotations
import argparse,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch,yaml
from ohr.data import IMAGE_SUFFIXES,read_rgb,to_tensor
from ohr.runtime import load_checkpoint,select_device,select_amp,autocast,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--root',required=True)
    p.add_argument('--data-yaml',required=True,help='Used for class names only; input root is explicit.')
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--amp',default='off',choices=['auto','off','bf16','fp16'])
    p.add_argument('--splits',nargs='+',default=['train','val','test'])
    a=p.parse_args();root=Path(a.root).resolve();out=Path(a.output).resolve()
    if out==root or root in out.parents:raise ValueError('Output must be outside source dataset.')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output directory must be empty.')
    device=select_device(a.device);amp=select_amp(a.amp,device)
    if device.type=='cpu':torch.set_num_threads(2)
    model,ck=load_checkpoint(a.checkpoint,device)
    with open(a.data_yaml,encoding='utf-8') as f:source=yaml.safe_load(f)
    if 'names' not in source:raise ValueError('Class names missing from data YAML.')
    config={'path':out.as_posix(),'names':source['names']};counts={};missing_labels=0
    with torch.inference_mode():
        for split in a.splits:
            if split not in ('train','val','test'):raise ValueError('Unexpected split name.')
            image_dir=root/'images'/split
            if not image_dir.exists():continue
            files=sorted(f for f in image_dir.rglob('*') if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
            if not files:continue
            destinations=set()
            for file in files:
                rel=file.relative_to(image_dir);dest=out/'images'/split/rel.with_suffix('.png')
                if dest in destinations:raise ValueError(f'Colliding output stem: {dest}')
                destinations.add(dest)
                raw=read_rgb(file,exif=False);x=to_tensor(raw)[None].to(device)
                with autocast(device,amp):y=model(x)
                pixels=np.rint(y[0].float().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                if pixels.shape[:2]!=(raw.height,raw.width):raise RuntimeError('Geometry changed.')
                dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(pixels).save(dest)
                label=root/'labels'/split/rel.with_suffix('.txt')
                if label.exists():
                    target=out/'labels'/split/rel.with_suffix('.txt');target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(label,target)
                else:missing_labels+=1
            config[split]=f'images/{split}';counts[split]=len(files)
    if not counts:raise ValueError('No splits/images exported.')
    out.mkdir(parents=True,exist_ok=True)
    (out/'data.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    write_json(out/'export_protocol.json',{'counts':counts,'missing_label_files':missing_labels,
            'checkpoint_sha256':sha256(a.checkpoint),'amp':amp,'exif_transpose':False,'resize':False,
            'warning':'Missing labels are interpreted by downstream YOLO as negatives; verify that this is intentional.'})
    print(config)


if __name__=='__main__':main()

```

## `tools/keypoints.py`
```python
"""Known-homography local feature test, not semantic landmark/pose evaluation.

Enhance each view independently: E(I) vs E(warp(I)), never just warp E(I).
This is a synthetic diagnostic; it does not establish real 3D-view invariance.
"""
from __future__ import annotations
import argparse,csv,hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from ohr.data import read_manifest,read_rgb,to_tensor
from ohr.runtime import load_checkpoint,select_device,write_json
from PIL import Image


def project(points,H):
    return cv2.perspectiveTransform(np.asarray(points,dtype=np.float32).reshape(-1,1,2),H).reshape(-1,2)


def feature_metrics(a,b,H,valid,detector_name='orb',nfeatures=1500,threshold=3.):
    detector=cv2.ORB_create(nfeatures=nfeatures) if detector_name=='orb' else cv2.SIFT_create(nfeatures=nfeatures)
    border=np.ones(a.shape[:2],np.uint8)*255;border[:16]=0;border[-16:]=0;border[:,:16]=0;border[:,-16:]=0
    mask=(border.astype(bool)&(valid>0)).astype(np.uint8)*255
    ka,da=detector.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),border)
    kb,db=detector.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),mask)
    result={'keypoints_a':len(ka),'keypoints_b':len(kb),'repeatability':0.,'ratio_matches':0,
            'correct_matches':0,'match_precision':0.,'ransac_inliers':0,'homography_corner_error_px':None}
    if not ka or not kb:return result
    pa=np.array([k.pt for k in ka]);pb=np.array([k.pt for k in kb]);pred=project(pa,H)
    h,w=a.shape[:2]
    inside=(pred[:,0]>=16)&(pred[:,0]<w-16)&(pred[:,1]>=16)&(pred[:,1]<h-16)
    back=project(pb,np.linalg.inv(H));inside_b=(back[:,0]>=16)&(back[:,0]<w-16)&(back[:,1]>=16)&(back[:,1]<h-16)
    p1,p2=pred[inside],pb[inside_b]
    if len(p1) and len(p2):
        # Greedy one-to-one spatial matches within the known-homography threshold.
        dist=np.linalg.norm(p1[:,None]-p2[None],axis=2);i,j=np.where(dist<=threshold)
        order=np.argsort(dist[i,j]);used_i=set();used_j=set()
        for q in order:
            ii,jj=int(i[q]),int(j[q])
            if ii not in used_i and jj not in used_j:used_i.add(ii);used_j.add(jj)
        result['repeatability']=len(used_i)/min(len(p1),len(p2))
    if da is None or db is None or len(db)<2:return result
    norm=cv2.NORM_HAMMING if detector_name=='orb' else cv2.NORM_L2
    matcher=cv2.BFMatcher(norm);matches=[]
    for pair in matcher.knnMatch(da,db,k=2):
        if len(pair)==2 and pair[0].distance<.75*pair[1].distance:
            m=pair[0]
            if inside[m.queryIdx] and inside_b[m.trainIdx]:matches.append(m)
    # One-to-one descriptors as well: keep the best source for each destination.
    unique={}
    for m in sorted(matches,key=lambda x:x.distance):unique.setdefault(m.trainIdx,m)
    matches=list(unique.values());result['ratio_matches']=len(matches)
    if not matches:return result
    src=np.array([pa[m.queryIdx] for m in matches],np.float32)
    dst=np.array([pb[m.trainIdx] for m in matches],np.float32)
    errors=np.linalg.norm(project(src,H)-dst,axis=1)
    result['correct_matches']=int((errors<=threshold).sum());result['match_precision']=float((errors<=threshold).mean())
    if len(matches)>=4:
        estimated,inliers=cv2.findHomography(src,dst,cv2.RANSAC,threshold)
        if estimated is not None and np.isfinite(estimated).all():
            corners=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
            error=float(np.linalg.norm(project(corners,estimated)-project(corners,H),axis=1).mean())
            if np.isfinite(error):result['homography_corner_error_px']=error
            result['ransac_inliers']=int(inliers.sum())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--checkpoint')
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--detector',choices=['orb','sift'],default='orb');p.add_argument('--max-side',type=int,default=640)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--trials',type=int,default=3)
    a=p.parse_args()
    if a.max_side<64 or a.trials<1:raise ValueError('Require max-side>=64 and trials>=1.')
    device=select_device(a.device);torch.set_num_threads(2);cv2.setRNGSeed(a.seed)
    model=None
    if a.checkpoint:model,_=load_checkpoint(a.checkpoint,device)
    rows=read_manifest(a.manifest,False);results=[]
    def enhanced(arr):
        if model is None:return arr
        with torch.inference_mode():
            y=model(torch.from_numpy(arr.astype(np.float32)/255).permute(2,0,1)[None].to(device))
        return np.rint(y[0].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    for row in rows:
        image=read_rgb(row['input']);scale=min(1.,a.max_side/max(image.size))
        if scale<1:image=image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.BILINEAR)
        raw=np.array(image);h,w=raw.shape[:2]
        if min(h,w)<64:raise ValueError('Keypoint evaluation needs images >=64x64.')
        ident=int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)
        for trial in range(a.trials):
            rng=np.random.default_rng(a.seed+ident+trial)
            A=cv2.getRotationMatrix2D((w/2,h/2),float(rng.uniform(-12,12)),float(rng.uniform(.9,1.1)))
            H=np.eye(3);H[:2]=A;H[0,2]+=rng.uniform(-.04,.04)*w;H[1,2]+=rng.uniform(-.04,.04)*h
            H[2,0]=rng.uniform(-.0001,.0001);H[2,1]=rng.uniform(-.0001,.0001)
            warped=cv2.warpPerspective(raw,H,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=cv2.warpPerspective(np.ones((h,w),np.uint8)*255,H,(w,h),flags=cv2.INTER_NEAREST)
            # Erosion excludes warp interpolation/border artifacts from keypoint support.
            valid=cv2.erode(valid,np.ones((17,17),np.uint8))
            modes=[('raw',raw,warped)]
            if model is not None:modes.append(('enhanced',enhanced(raw),enhanced(warped)))
            for name,im1,im2 in modes:
                result=feature_metrics(im1,im2,H,valid,a.detector)
                results.append({'id':row['id'],'trial':trial,'method':name,**result})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'keypoints.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    write_json(out/'protocol.json',{'arguments':vars(a),'opencv':cv2.__version__,
          'note':'Synthetic known homographies, threshold=3 px, ratio=0.75; not real-view matching or semantic keypoints.'})
    print(f'{len(results)} rows saved to {out}')


if __name__=='__main__':main()

```

## `tools/make_ablations.py`
```python
"""Generate, but do not secretly launch, a predeclared controlled experiment grid."""
from __future__ import annotations
import argparse,copy
from pathlib import Path
import yaml
from ohr.runtime import load_config,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/small.yaml');p.add_argument('--output',default='configs/ablations')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=p.parse_args();base=load_config(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    variants={
      'full':{},
      'no_gate':{'model':{'use_reliability':False}},
      'no_affine':{'model':{'use_affine':False}},
      'diag_only':{'model':{'use_cross_channel':False}},
      'no_gain_condition':{'model':{'use_gain_condition':False}},
      'fixed_noise':{'model':{'use_noise_adaptation':False}},
      'no_edge':{'loss':{'edge':0.0}},
      'no_wavelet_loss':{'loss':{'wavelet':0.0}},
      'small_legacy_loss':{'loss':{'name':'legacy'}},
      'no_gate_legacy_loss':{'model':{'use_reliability':False},'loss':{'name':'legacy'}},
      'legacy_retrained':{'model':{'name':'legacy'},'loss':{'name':'legacy'}},
      'legacy_proposed_loss':{'model':{'name':'legacy'},'loss':{'name':'proposed'}},
    }
    runs=[]
    for name,overrides in variants.items():
        for seed in a.seeds:
            cfg=copy.deepcopy(base)
            for section,change in overrides.items():cfg[section].update(change)
            cfg['train']['seed']=seed;cfg['run_dir']=f'runs/{name}_seed{seed}'
            path=out/f'{name}_seed{seed}.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            runs.append({'name':name,'seed':seed,'command':f'python train.py --config {path.as_posix()} --device cuda'})
    write_json(out/'plan.json',{'runs':runs,'note':'Full grid is expensive. Pilot selected comparisons first; do not tune on test.'})
    print(f'Generated {len(runs)} configurations. No training was launched.')


if __name__=='__main__':main()

```

## `tools/make_manifest.py`
```python
"""Pair by relative path WITHOUT extension; never by directory sort position."""
from __future__ import annotations
import argparse,csv,os
from pathlib import Path
from ohr.data import IMAGE_SUFFIXES


def scan(root):
    result={}
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES:
            key=f.relative_to(root).with_suffix('').as_posix()
            if key in result:raise ValueError(f'Duplicate image key: {key}')
            result[key]=f.resolve()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',required=True);p.add_argument('--target-dir')
    p.add_argument('--output',required=True)
    p.add_argument('--ids',help='Optional official split list: exact relative keys, one per line, without extension.')
    p.add_argument('--groups',help='Optional CSV with id,group. Scene/video/sequence group, not an arbitrary label.')
    a=p.parse_args();raw=scan(Path(a.input_dir));target=scan(Path(a.target_dir)) if a.target_dir else {}
    if not raw:raise ValueError('No input images found.')
    ids=sorted(raw)
    if a.ids:ids=[s.strip() for s in Path(a.ids).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate ids in split list.')
    if a.target_dir and not a.ids and set(raw)!=set(target):
        raise ValueError(f'Input/target key mismatch: input-only={sorted(set(raw)-set(target))[:5]}, target-only={sorted(set(target)-set(raw))[:5]}')
    groups={}
    if a.groups:
        with open(a.groups,encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['id'] in groups:raise ValueError('Duplicate group id.')
                groups[row['id']]=row['group']
    out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    def relative(f):
        try:return Path(os.path.relpath(f,out.parent)).as_posix()
        except ValueError:return str(f)  # Windows different drive
    records=[]
    for key in ids:
        if key not in raw or (a.target_dir and key not in target):raise ValueError(f'Unmatched key: {key}')
        records.append({'id':key,'input':relative(raw[key]),
                        'target':relative(target[key]) if a.target_dir else '',
                        'group':groups.get(key,'')})
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','input','target','group']);w.writeheader();w.writerows(records)
    print(f'{len(records)} entries -> {out}. No split was inferred.')


if __name__=='__main__':main()

```

## `tools/make_toy_data.py`
```python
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

```

## `tools/noise_stress.py`
```python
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

```

## `tools/split_manifest.py`
```python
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

```

## `train.py`
```python
"""Train from explicit paired manifests. Resume is supported at epoch boundaries."""
from __future__ import annotations
import argparse
import csv
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ohr.data import PairedDataset
from ohr.losses import compute_loss
from ohr.model import build_model, ModelConfig, OHRSmall
from ohr.runtime import (load_config,select_device,select_amp,autocast,seed_everything,
                         environment,write_json,sha256,forward_model,atomic_save)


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
    source_hashes['train.py']=sha256(__file__)
    if args.init:
        ck=torch.load(args.init,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'],strict=True)
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=True)
        if Path(args.resume).resolve().parent!=run.resolve():
            raise ValueError('Resume into the original run directory; use --init for a new run.')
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
    if start>=epochs:raise ValueError('Training budget already completed.')
    metadata={'config':cfg,'model_config':mc,'environment':environment(),'amp_effective':amp,
              'parameters':sum(p.numel() for p in model.parameters()),'manifest_hashes':hashes,
              'source_hashes':source_hashes,'train_count':len(train),'validation_count':len(val),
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
                    loss,_=compute_loss(y,t,x,aux,cfg['loss'])
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch={epoch}, batch={step}')
                scale=x.shape[0]/n
                scaler.scale(loss*scale).backward()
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
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            'smoke_test':bool(args.max_train_batches or args.max_val_images or dc.get('synthetic_smoke_data',False))}
        atomic_save(ck,run/'last.pt')
        if improved:atomic_save(ck,run/'best.pt')
        row=[epoch+1,lr,total_loss/max(seen,1),score,train_seconds,val_seconds,seen/max(train_seconds,1e-9),
             strength,qtotal/max(qcount,1),peak_a,peak_r]
        with history.open('a',newline='',encoding='utf-8') as f:csv.writer(f).writerow(row)
        print(f'Epoch {epoch+1}/{epochs}: loss={row[2]:.5f} valPSNR={score:.4f} '
              f'best={best:.4f}@{best_epoch+1} train={train_seconds:.1f}s q={row[8]:.3f}',flush=True)
        if args.stop_after_epoch and epoch+1>=args.stop_after_epoch:
            print('Paused at epoch boundary. Resume last.pt with the original config.',flush=True)
            break
    write_json(run/'summary.json',{'best_epoch':best_epoch+1,'best_validation_psnr_db':best,
                                  'completed_epochs':epoch+1,'smoke_test':bool(args.max_train_batches or args.max_val_images or dc.get('synthetic_smoke_data',False))})


if __name__=='__main__':main()

```

## `configs/legacy.yaml`
```yaml
# Unmodified uploaded network, retrained under the explicitly declared new split.
model:
  name: legacy
data:
  train_manifest: data/manifests/train.csv
  val_manifest: data/manifests/val.csv
  side: 256
  train_geometry: resize
  val_geometry: resize
train:
  seed: 42
  epochs: 64
  batch: 8
  microbatch: 4
  workers: 0
  amp: auto
  lr: 0.001
  min_lr: 0.00004
  weight_decay: 0.001
  warmup_epochs: 3
  grad_clip: 5.0
  reliability_start: 3
  reliability_ramp: 8
  selection_start_epoch: 11
  deterministic: false
loss:
  name: legacy
run_dir: runs/legacy_seed42

```

## `configs/small.yaml`
```yaml
# Proposed main model, NOT a pretrained model and NOT verified to beat the baseline.
model:
  name: ohr_small
  width: 80
  expansion: 2
  levels: 3
  coefficient_side: 256
  gain_limit: 4.0
  offset_limit: 0.5
  matrix_row_bound: 0.5
  q_floor: 0.10
  use_affine: true
  use_reliability: true
  use_cross_channel: true
  use_gain_condition: true
  use_noise_adaptation: true
data:
  train_manifest: data/manifests/train.csv
  val_manifest: data/manifests/val.csv
  side: 256
  train_geometry: resize
  val_geometry: resize
train:
  seed: 42
  epochs: 64
  batch: 8
  microbatch: 4
  workers: 0
  amp: auto
  lr: 0.001
  min_lr: 0.00004
  weight_decay: 0.001
  warmup_epochs: 3
  grad_clip: 5.0
  reliability_start: 3
  reliability_ramp: 8
  selection_start_epoch: 11
  deterministic: false
loss:
  name: proposed
  pixel: 1.0
  ssim: 0.2
  low: 0.3
  edge: 0.15
  wavelet: 0.05
  gamut: 0.02
  smooth: 0.001
  noise_prior: 0.001
run_dir: runs/small_seed42

```

## `configs/small512_finetune.yaml`
```yaml
model:
  name: ohr_small
  width: 80
  expansion: 2
  levels: 3
  coefficient_side: 256
  gain_limit: 4.0
  offset_limit: 0.5
  matrix_row_bound: 0.5
  q_floor: 0.1
  use_affine: true
  use_reliability: true
  use_cross_channel: true
  use_gain_condition: true
  use_noise_adaptation: true
data:
  train_manifest: data/manifests/train.csv
  val_manifest: data/manifests/val.csv
  side: 512
  train_geometry: crop
  val_geometry: resize
train:
  seed: 42
  epochs: 32
  batch: 8
  microbatch: 1
  workers: 0
  amp: auto
  lr: 0.0001
  min_lr: 1.0e-05
  weight_decay: 0.001
  warmup_epochs: 2
  grad_clip: 5.0
  reliability_start: 0
  reliability_ramp: 1
  selection_start_epoch: 1
  deterministic: false
loss:
  name: proposed
  pixel: 1.0
  ssim: 0.2
  low: 0.3
  edge: 0.15
  wavelet: 0.05
  gamut: 0.02
  smooth: 0.001
  noise_prior: 0.001
run_dir: runs/small512_finetune_seed42

```

## `requirements.txt`
```text
# Install the CUDA-enabled torch wheel separately; see README.
numpy>=1.26,<3
Pillow>=10.4,<13
PyYAML>=6.0.2,<7
scikit-image>=0.24,<0.27
pytest>=8,<10

```

## `requirements-optional.txt`
```text
# Optional downstream/NR adapters. Not required for model training.
# Freeze exact versions after validating on your own machine.
opencv-python>=4.10,<5
ultralytics>=8.3,<9
pyiqa>=0.1.13,<0.2

```

## `pytest.ini`
```text
[pytest]
addopts = -ra
testpaths = tests

```
