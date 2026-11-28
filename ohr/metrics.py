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

