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

