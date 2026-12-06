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
    gain_blind_q: bool = False
    spatial_mean_q: bool = False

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

    def _reliability_gate(self, energy, noise_var, rho):
        signal = (energy-noise_var).clamp_min(0)
        score = torch.log(signal+1e-8)-torch.log(noise_var+1e-8)+rho
        return self.config.q_floor+(1-self.config.q_floor)*torch.sigmoid(score)

    def _recovery_context(self, feature):
        return None

    def _detail_residual(self, context, band, q, image, log_gain, log_noise_scale, level):
        return None

    def _low_residual(self, context, low, log_gain, offset):
        return None

    def forward(self, image: Tensor, return_aux: bool = False, *, spatial: bool = False):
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
            field = self.band_head(torch.cat((feature, conditioning, scale), 1)).float()
            if self.config.gain_blind_q:
                neutral = torch.cat((torch.zeros_like(conditioning[:, :3]), conditioning[:, 3:]), 1)
                rho = self.band_head(torch.cat((feature, neutral, scale), 1))[:, 27:].float()
                field = torch.cat((field[:, :27], rho), 1)
            fields.append(field)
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
            context = self._recovery_context(feature)
            q_fields, residual_energy = [], []
            for level, (detail, field) in enumerate(zip(details,fields), 1):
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
                q = self._reliability_gate(energy, noise_var, rho)
                if self.config.use_reliability:
                    q = 1-self.reliability_strength*(1-q)
                else:
                    q = torch.ones_like(q)
                # Suppress coefficients BEFORE cross-channel mixing. No full-image
                # identity bypass is added afterwards, so noise is not reintroduced.
                if self.config.spatial_mean_q:
                    q = q.mean(dim=(-2, -1), keepdim=True).expand_as(q)
                reliable = q*band
                change = (matrices*reliable[:,:,None]).sum(dim=3)
                restored_band = reliable + change
                residual = self._detail_residual(context, band, q, image, log_gain,
                                                 log_noise_scale, level)
                if residual is not None:
                    restored_band = restored_band + residual
                if spatial:
                    q_fields.append(q)
                    residual_energy.append(band.new_zeros(b) if residual is None
                                           else residual.square().flatten(1).sum(1))
                restored.append(restored_band.permute(0,2,1,3,4))
                q_means.append(q.mean((1,2,3,4)))
            low_update = self._low_residual(context, low, log_gain, offset)
            if low_update is not None:
                low = low + low_update
            reconstructed = reconstruct(low,restored)
            # Apply affine field AFTER exact IWT; no false commutation assumption.
            output = resize(log_gain,image.shape[-2:]).exp()*reconstructed+resize(offset,image.shape[-2:])
            output = output[...,:original_size[0],:original_size[1]]
        if not return_aux:
            return output
        auxiliary = {'log_gain':log_gain,'offset':offset,'log_noise_scale':log_noise_scale,
                     'q_mean':torch.stack(q_means,1),'sigma_ref':sigma_ref}
        if spatial:
            auxiliary.update(q_fields=q_fields, residual_energy=torch.stack(residual_energy, 1),
                             low_energy=(low.new_zeros(low.shape[0]) if low_update is None
                                         else low_update.square().flatten(1).sum(1)))
        return output, auxiliary


def build_model(config: dict | ModelConfig | None = None) -> nn.Module:
    settings = asdict(config) if isinstance(config, ModelConfig) else config or {}
    if settings.get('name') == 'ohr_recovery':
        from .recovery import RecoveryConfig, RecoverySmall
        return RecoverySmall(RecoveryConfig(**settings))
    c = ModelConfig(**settings)
    if c.name == 'legacy':
        from .legacy_model import MultibandEnhancer
        return MultibandEnhancer()
    if c.name != 'ohr_small':
        raise ValueError(f'Unknown model: {c.name}')
    return OHRSmall(c)

