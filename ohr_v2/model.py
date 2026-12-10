"""OHR-UIE v2.0 architecture.

Three orthogonal innovations tailored for All-in-One cross-domain underwater
image enhancement and zero-shot leave-one-domain-out (LODO) safety:
1. Wavelet-native orientation-aware pyramid encoder with style-debiased
   normalization (half InstanceNorm2d + half GroupNorm).
2. Analytic gain-noise variance coupled reliability gating in orthonormal Haar
   high-frequency subbands using local+global HH1 MAD noise estimation.
3. Cross-channel low-frequency LL3 restoration + end-to-end luminance/chroma
   decoupled region-wise safety self-modulation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ohr.wavelet import decompose, pad_to_multiple, reconstruct


def _resize(x: Tensor, size: Tuple[int, int]) -> Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


@dataclass
class OHRv2Config:
    ablation: str = "full"
    c1: int = 32
    c2: int = 56
    c3: int = 96
    band_feat_dim: int = 48
    gain_limit: float = 4.0
    offset_limit: float = 0.5
    matrix_row_bound: float = 0.6
    ll_row_bound: float = 0.75
    q_floor: float = 0.10
    alpha_floor: float = 0.25
    use_style_debias: bool = True
    use_analytic_gain_noise: bool = True
    spatial_mean_q: bool = False
    use_cross_ll: bool = True
    use_safety_gate: bool = True

    @classmethod
    def from_ablation(cls, ablation: str = "full") -> "OHRv2Config":
        cfg = cls(ablation=ablation)
        if ablation == "full":
            return cfg
        if ablation == "no_style_debias":
            cfg.use_style_debias = False
        elif ablation == "no_gain_noise":
            cfg.use_analytic_gain_noise = False
        elif ablation == "spatial_mean_q":
            cfg.spatial_mean_q = True
        elif ablation == "no_cross_ll":
            cfg.use_cross_ll = False
        elif ablation == "no_safety_gate":
            cfg.use_safety_gate = False
        else:
            raise ValueError(f"Unknown ablation preset: {ablation}")
        return cfg


class StyleDebiasedNorm(nn.Module):
    """Split channels: half InstanceNorm2d (style debias), half GroupNorm (absolute cues)."""

    def __init__(self, channels: int, use_style_debias: bool = True):
        super().__init__()
        if channels % 8 != 0:
            raise ValueError(f"channels must be divisible by 8, got {channels}")
        self.use_style_debias = use_style_debias
        if use_style_debias:
            half = channels // 2
            self.inorm = nn.InstanceNorm2d(half, affine=True, track_running_stats=False)
            self.gnorm = nn.GroupNorm(4, half)
        else:
            self.gnorm = nn.GroupNorm(8, channels)

    def forward(self, x: Tensor) -> Tensor:
        if not self.use_style_debias:
            return self.gnorm(x)
        x1, x2 = x.chunk(2, dim=1)
        return torch.cat((self.inorm(x1), self.gnorm(x2)), dim=1)


class WaveletBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, use_style_debias: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
        )
        self.norm = StyleDebiasedNorm(channels, use_style_debias=use_style_debias)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: Tensor) -> Tensor:
        h = F.silu(self.norm(self.dw(x)))
        h = self.pw2(F.silu(self.pw1(h)))
        return x + self.scale * h


class OrientSubbandStem(nn.Module):
    """Orientation-specific stem for Haar detail subbands [B, 3(RGB), 3(LH/HL/HH), H, W]."""

    def __init__(self, out_ch: int, use_style_debias: bool = True):
        super().__init__()
        sub = max(8, (out_ch // 2 // 4) * 4)
        self.lh_conv = nn.Conv2d(3, sub, (3, 1), padding=(1, 0))
        self.hl_conv = nn.Conv2d(3, sub, (1, 3), padding=(0, 1))
        self.hh_conv = nn.Conv2d(3, sub, 3, padding=1)
        self.fuse = nn.Conv2d(sub * 3, out_ch, 1)
        self.norm = StyleDebiasedNorm(out_ch, use_style_debias=use_style_debias)

    def forward(self, detail: Tensor) -> Tensor:
        lh = detail[:, :, 0]
        hl = detail[:, :, 1]
        hh = detail[:, :, 2]
        feat = torch.cat((self.lh_conv(lh), self.hl_conv(hl), self.hh_conv(hh)), dim=1)
        return F.silu(self.norm(self.fuse(feat)))


class DepthwiseDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))


class WaveletNativeEncoder(nn.Module):
    """3-scale Haar wavelet-native encoder-decoder producing u1 (H/2), u2 (H/4), u3 (H/8)."""

    def __init__(self, c1: int, c2: int, c3: int, use_style_debias: bool = True):
        super().__init__()
        self.stem1 = OrientSubbandStem(c1, use_style_debias=use_style_debias)
        self.enc1 = nn.Sequential(
            WaveletBlock(c1, 1, use_style_debias),
            WaveletBlock(c1, 2, use_style_debias),
        )

        self.down12 = DepthwiseDown(c1, c2)
        self.stem2 = OrientSubbandStem(c2, use_style_debias=use_style_debias)
        self.merge2 = nn.Conv2d(c2 * 2, c2, 1)
        self.enc2 = nn.Sequential(
            WaveletBlock(c2, 1, use_style_debias),
            WaveletBlock(c2, 2, use_style_debias),
        )

        self.down23 = DepthwiseDown(c2, c3)
        self.stem3 = OrientSubbandStem(c3 // 2, use_style_debias=use_style_debias)
        self.low_stem = nn.Sequential(
            nn.Conv2d(9, c3 // 2, 3, padding=1),
            StyleDebiasedNorm(c3 // 2, use_style_debias=False),
            nn.SiLU(inplace=True),
        )
        self.merge3 = nn.Conv2d(c3 + c3 // 2 + c3 // 2, c3, 1)
        self.enc3 = nn.Sequential(
            WaveletBlock(c3, 1, use_style_debias),
            WaveletBlock(c3, 2, use_style_debias),
            WaveletBlock(c3, 1, use_style_debias),
        )
        self.summary3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c3, c3, 1),
            nn.SiLU(inplace=True),
        )

        self.dec3_proj = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, 1),
            nn.SiLU(inplace=True),
            WaveletBlock(c3, 1, use_style_debias),
        )
        self.dec2_proj = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, 1),
            nn.SiLU(inplace=True),
            WaveletBlock(c2, 1, use_style_debias),
            WaveletBlock(c2, 1, use_style_debias),
        )
        self.dec1_proj = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, 1),
            nn.SiLU(inplace=True),
            WaveletBlock(c1, 1, use_style_debias),
        )

    def forward(
        self, low_3: Tensor, details: List[Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        d1, d2, d3 = details
        f1 = self.enc1(self.stem1(d1))

        f2_in = torch.cat((self.down12(f1), self.stem2(d2)), dim=1)
        f2 = self.enc2(self.merge2(f2_in))

        low_norm = low_3 / 8.0  # 3-level orthonormal Haar scales DC by 2^3 = 8
        low_mean = low_norm.mean(dim=(-2, -1), keepdim=True).expand_as(low_norm)
        low_std = low_norm.std(dim=(-2, -1), keepdim=True, unbiased=False).expand_as(low_norm)
        f_low = self.low_stem(torch.cat((2.0 * low_norm - 1.0, 2.0 * low_mean - 1.0, low_std), dim=1))
        f3_in = torch.cat((self.down23(f2), self.stem3(d3), f_low), dim=1)
        f3 = self.enc3(self.merge3(f3_in))

        g3 = self.summary3(f3).expand_as(f3)
        u3 = self.dec3_proj(torch.cat((f3, g3), dim=1))
        u2 = self.dec2_proj(torch.cat((_resize(u3, f2.shape[-2:]), f2), dim=1))
        u1 = self.dec1_proj(torch.cat((_resize(u2, f1.shape[-2:]), f1), dim=1))
        return u1, u2, u3


class RegionSafetyGate(nn.Module):
    """End-to-end luminance/chroma decoupled region-wise safety self-modulation."""

    def __init__(self, feat_ch: int, alpha_floor: float = 0.25):
        super().__init__()
        self.alpha_floor = alpha_floor
        self.net = nn.Sequential(
            nn.Conv2d(feat_ch + 9, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        # sigmoid(2.4) ~ 0.917 -> alpha ~ 0.25 + 0.75 * 0.917 = 0.938 at init
        nn.init.constant_(self.net[-1].bias, 2.4)

    def forward(
        self,
        raw_img: Tensor,
        y_raw: Tensor,
        gain_full: Tensor,
        sigma_full: Tensor,
        u2: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        gamut_risk = F.relu(-y_raw) + F.relu(y_raw - 1.0)
        noise_risk = gain_full * sigma_full
        delta_y = y_raw - raw_img
        mag_risk = delta_y.abs()
        risk_maps = torch.cat((gamut_risk, noise_risk, mag_risk), dim=1)
        risk_ds = F.adaptive_avg_pool2d(risk_maps, u2.shape[-2:])
        logits = self.net(torch.cat((u2.float(), risk_ds), dim=1))
        alphas = self.alpha_floor + (1.0 - self.alpha_floor) * torch.sigmoid(_resize(logits, raw_img.shape[-2:]))
        alpha_l, alpha_c = alphas[:, 0:1], alphas[:, 1:2]

        luma_w = raw_img.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        delta_l = (delta_y * luma_w).sum(dim=1, keepdim=True)
        delta_c = delta_y - delta_l
        out = raw_img + alpha_l * delta_l + alpha_c * delta_c
        return out, alpha_l, alpha_c


class OHRv2Net(nn.Module):
    """Wavelet-native, gain-noise coupled, safety-modulated underwater enhancer."""

    def __init__(self, config: Optional[OHRv2Config] = None):
        super().__init__()
        self.config = config or OHRv2Config()
        c = self.config

        self.encoder = WaveletNativeEncoder(c.c1, c.c2, c.c3, use_style_debias=c.use_style_debias)

        # Project multi-scale encoder features to a unified dimension for shared band_head
        self.proj1 = nn.Sequential(nn.Conv2d(c.c1, c.band_feat_dim, 1), nn.SiLU(inplace=True))
        self.proj2 = nn.Sequential(nn.Conv2d(c.c2, c.band_feat_dim, 1), nn.SiLU(inplace=True))
        self.proj3 = nn.Sequential(nn.Conv2d(c.c3, c.band_feat_dim, 1), nn.SiLU(inplace=True))

        self.color_head = nn.Conv2d(c.c3, 6, 1)
        self.noise_head = nn.Conv2d(c.c3, 3, 1)
        self.cross_ll_head = nn.Conv2d(c.c3, 9, 1)
        self.band_head = nn.Sequential(
            nn.Conv2d(c.band_feat_dim + 10, 32, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 36, 1),
        )
        for layer in (self.color_head, self.noise_head, self.cross_ll_head, self.band_head[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.safety_gate = RegionSafetyGate(c.c2, alpha_floor=c.alpha_floor)
        self.register_buffer("reliability_strength", torch.tensor(1.0))

    def set_reliability_strength(self, value: float) -> None:
        self.reliability_strength.fill_(float(min(1.0, max(0.0, value))))

    def _reliability_gate(
        self, energy: Tensor, noise_var: Tensor, eff_noise_var: Tensor, rho: Tensor
    ) -> Tensor:
        signal = (energy - noise_var).clamp_min(0.0)
        score = torch.log(signal + 1e-8) - torch.log(eff_noise_var + 1e-8) + rho
        return self.config.q_floor + (1.0 - self.config.q_floor) * torch.sigmoid(score)

    def forward(
        self, image: Tensor, return_aux: bool = False
    ) -> Tensor | Tuple[Tensor, Dict[str, object]]:
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("Expected floating point NCHW RGB tensor.")

        c = self.config
        padded, orig_size = pad_to_multiple(image, 8)
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            img_f = padded.float()
            low_3, details = decompose(img_f, 3)

        u1, u2, u3 = self.encoder(low_3, details)

        color = self.color_head(u3).float()
        log_gain = math.log(c.gain_limit) * color[:, :3].tanh()
        offset = c.offset_limit * color[:, 3:].tanh()
        log_noise_scale = math.log(4.0) * self.noise_head(u3).float().tanh()
        cross_ll_raw = self.cross_ll_head(u3).float()

        feat_maps = (self.proj1(u1), self.proj2(u2), self.proj3(u3))
        fields = []
        for level, feat in enumerate(feat_maps):
            sz = feat.shape[-2:]
            cond = torch.cat(
                (
                    _resize(log_gain, sz),
                    _resize(offset, sz),
                    _resize(log_noise_scale, sz),
                    feat.new_full((img_f.shape[0], 1, *sz), level / 2.0),
                ),
                dim=1,
            ).to(feat.dtype)
            fields.append(self.band_head(torch.cat((feat, cond), dim=1)).float())

        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            hh1 = details[0][:, :, 2].detach()
            b = hh1.shape[0]
            hh1_flat = hh1.flatten(2)
            med = hh1_flat.median(dim=2, keepdim=True).values
            sigma_global = ((hh1_flat - med).abs().median(dim=2).values / 0.67448975).clamp(0.002, 0.10)
            local_mean = F.avg_pool2d(hh1, 7, stride=1, padding=3, count_include_pad=False)
            sigma_local = (
                F.avg_pool2d((hh1 - local_mean).abs(), 7, stride=1, padding=3, count_include_pad=False)
                / 0.79788456
            ).clamp(0.002, 0.15)
            sigma_base = 0.5 * sigma_global[:, :, None, None] + 0.5 * sigma_local

            restored_details: List[Tensor] = []
            q_means: List[Tensor] = []
            q_maps: List[Tensor] = []

            for detail, field in zip(details, fields):
                _, _, _, h, w = detail.shape
                matrices = (c.matrix_row_bound / 3.0) * field[:, :27].reshape(b, 3, 3, 3, h, w).tanh()
                band = detail.permute(0, 2, 1, 3, 4)  # B, orient, RGB, H, W
                rho = 2.0 * field[:, 27:].reshape(b, 3, 3, h, w).tanh()

                sigma_l = _resize(sigma_base, (h, w)) * _resize(log_noise_scale, (h, w)).exp()
                noise_var = sigma_l.square()[:, None]
                if c.use_analytic_gain_noise:
                    gain_l = _resize(log_gain, (h, w)).exp()
                    eff_noise_var = (gain_l * sigma_l).square()[:, None]
                else:
                    eff_noise_var = noise_var

                energy = F.avg_pool2d(
                    band.reshape(b, 9, h, w).square(),
                    3,
                    stride=1,
                    padding=1,
                    count_include_pad=False,
                ).reshape(b, 3, 3, h, w)

                q = self._reliability_gate(energy, noise_var, eff_noise_var, rho)
                q = 1.0 - self.reliability_strength * (1.0 - q)
                if c.spatial_mean_q:
                    q = q.mean(dim=(-2, -1), keepdim=True).expand_as(q)

                reliable = q * band
                change = (matrices * reliable[:, :, None]).sum(dim=3)
                restored_band = reliable + change
                restored_details.append(restored_band.permute(0, 2, 1, 3, 4))
                q_means.append(q.mean(dim=(1, 2, 3, 4)))
                if return_aux:
                    q_maps.append(q)

            if c.use_cross_ll:
                _, _, h3, w3 = low_3.shape
                off_mask = 1.0 - torch.eye(3, device=img_f.device)[None, :, :, None, None]
                m_off = (c.ll_row_bound / 2.0) * cross_ll_raw.reshape(b, 3, 3, h3, w3).tanh() * off_mask
                low_restored = low_3 + (m_off * low_3[:, None]).sum(dim=2)
            else:
                low_restored = low_3

            rec = reconstruct(low_restored, restored_details)
            full_sz = img_f.shape[-2:]
            gain_full = _resize(log_gain, full_sz).exp()
            offset_full = _resize(offset, full_sz)
            y_raw = gain_full * rec + offset_full

            if c.use_safety_gate:
                sigma_full = _resize(sigma_base, full_sz) * _resize(log_noise_scale, full_sz).exp()
                out, alpha_l, alpha_c = self.safety_gate(img_f, y_raw, gain_full, sigma_full, u2)
            else:
                out = y_raw
                alpha_l = img_f.new_ones((b, 1, *full_sz))
                alpha_c = img_f.new_ones((b, 1, *full_sz))

            out = out[..., : orig_size[0], : orig_size[1]]

        if not return_aux:
            return out

        oh, ow = orig_size
        aux: Dict[str, object] = {
            "log_gain": log_gain,
            "gain_full": gain_full[..., :oh, :ow],
            "offset": offset,
            "log_noise_scale": log_noise_scale,
            "sigma_base": sigma_base,
            "q_mean": torch.stack(q_means, dim=1),
            "q_maps": q_maps,
            "alpha_l": alpha_l[..., :oh, :ow],
            "alpha_c": alpha_c[..., :oh, :ow],
        }
        return out, aux


def build_ohr_v2(ablation: str = "full", **overrides) -> OHRv2Net:
    cfg = OHRv2Config.from_ablation(ablation)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return OHRv2Net(cfg)
