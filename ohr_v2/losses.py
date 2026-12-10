"""FP32 composite wavelet + fidelity + safety losses for OHR-UIE v2.0."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ohr.losses import ssim_box5_per_image, total_variation
from ohr.wavelet import decompose, pad_to_multiple


def charbonnier(x: Tensor, eps: float = 1e-3) -> Tensor:
    return (x.square() + eps * eps).sqrt().mean()


class Gauss11SSIM(nn.Module):
    def __init__(self):
        super().__init__()
        t = torch.arange(-5, 6, dtype=torch.float32)
        g = torch.exp(-t.square() / (2.0 * 1.5 ** 2))
        g = g / g.sum()
        self.register_buffer("kernel", torch.outer(g, g).expand(3, 1, 11, 11).contiguous())

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        k = self.kernel.to(device=pred.device, dtype=pred.dtype)
        mx = F.conv2d(pred, k, groups=3)
        my = F.conv2d(target, k, groups=3)
        vx = (F.conv2d(pred * pred, k, groups=3) - mx * mx).clamp_min(0.0)
        vy = (F.conv2d(target * target, k, groups=3) - my * my).clamp_min(0.0)
        cov = F.conv2d(pred * target, k, groups=3) - mx * my
        num = (2.0 * mx * my + 1e-4) * (2.0 * cov + 9e-4)
        den = (mx.square() + my.square() + 1e-4) * (vx + vy + 9e-4)
        return (num / den).mean()


class OHRv2Loss(nn.Module):
    def __init__(
        self,
        w_charb: float = 1.0,
        w_mse: float = 6.0,
        w_logmse: float = 0.04,
        w_ssim_box5: float = 0.35,
        w_ssim_g11: float = 0.20,
        w_wavelet: float = 0.05,
        w_gamut: float = 0.05,
        w_smooth: float = 0.001,
        w_noise_prior: float = 0.001,
    ):
        super().__init__()
        self.gauss11 = Gauss11SSIM()
        self.w_charb = w_charb
        self.w_mse = w_mse
        self.w_logmse = w_logmse
        self.w_ssim_box5 = w_ssim_box5
        self.w_ssim_g11 = w_ssim_g11
        self.w_wavelet = w_wavelet
        self.w_gamut = w_gamut
        self.w_smooth = w_smooth
        self.w_noise_prior = w_noise_prior

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        aux: Optional[Dict[str, object]] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            t = target.float()
            p_clip = p.clamp(0.0, 1.0)

            l_charb = charbonnier(p - t)
            l_mse = F.mse_loss(p, t)
            l_logmse = ((p - t).square().mean(dim=(1, 2, 3)) + 1e-4).log().mean()
            l_box5 = 1.0 - ssim_box5_per_image(p_clip, t).mean()
            l_g11 = 1.0 - self.gauss11(p_clip, t)

            pp, _ = pad_to_multiple(p_clip, 8)
            tt, _ = pad_to_multiple(t, 8)
            _, pd = decompose(pp, 3)
            _, td = decompose(tt, 3)
            l_wavelet = sum(charbonnier((a - b) / (2 ** (i + 1))) for i, (a, b) in enumerate(zip(pd, td))) / 3.0

            l_gamut = (F.relu(-p) + F.relu(p - 1.0)).mean()
            l_smooth = p.new_zeros(())
            l_noise = p.new_zeros(())
            if aux is not None:
                l_smooth = total_variation(aux["log_gain"]) + total_variation(aux["offset"])
                l_noise = aux["log_noise_scale"].square().mean()

            total = (
                self.w_charb * l_charb
                + self.w_mse * l_mse
                + self.w_logmse * l_logmse
                + self.w_ssim_box5 * l_box5
                + self.w_ssim_g11 * l_g11
                + self.w_wavelet * l_wavelet
                + self.w_gamut * l_gamut
                + self.w_smooth * l_smooth
                + self.w_noise_prior * l_noise
            )
            stats = {
                "loss": float(total.detach()),
                "charb": float(l_charb.detach()),
                "mse": float(l_mse.detach()),
                "logmse": float(l_logmse.detach()),
                "box5": float(l_box5.detach()),
                "g11": float(l_g11.detach()),
                "wavelet": float(l_wavelet.detach()),
                "gamut": float(l_gamut.detach()),
            }
            return total, stats
