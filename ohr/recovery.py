"""Optional recovery branches for OHR-Small. All Haar arithmetic uses FP32."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelConfig, OHRSmall, resize


@dataclass
class RecoveryConfig(ModelConfig):
    name: str = 'ohr_recovery'
    soft_gate: bool = False
    recovery: str = 'none'
    condition_q: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.recovery not in {'none', 'detail', 'low'}:
            raise ValueError(f'Unknown recovery head: {self.recovery}')


def soft_reliability(energy, noise_var, rho, floor):
    return floor + (1 - floor) * energy / (energy + (-rho).exp() * noise_var + 1e-8)


class LocalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depth = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.point = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + self.point(F.silu(self.depth(x)))


class RecoveryHead(nn.Module):
    def __init__(self, feature_width, inputs, outputs):
        super().__init__()
        self.context = nn.Conv2d(feature_width, 8, 1)
        self.local = nn.Sequential(nn.Conv2d(inputs, 32, 1), nn.SiLU(),
                                   LocalBlock(32), LocalBlock(32), nn.Conv2d(32, outputs, 1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)


class RecoverySmall(OHRSmall):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer('gate_transition', torch.tensor(0.0))
        if config.recovery == 'detail':
            self.recovery_head = RecoveryHead(config.width, 36, 9)
        elif config.recovery == 'low':
            self.recovery_head = RecoveryHead(config.width, 17, 3)
        else:
            self.recovery_head = None

    def set_gate_transition(self, beta):
        if not 0 <= beta <= 1:
            raise ValueError('Gate transition must be within [0,1].')
        self.gate_transition.fill_(beta)

    def _reliability_gate(self, energy, noise_var, rho):
        hard = super()._reliability_gate(energy, noise_var, rho)
        if not self.config.soft_gate:
            return hard
        soft = soft_reliability(energy, noise_var, rho, self.config.q_floor)
        beta = self.gate_transition
        return (1 - beta) * hard + beta * soft

    def _recovery_context(self, feature):
        return None if self.recovery_head is None else self.recovery_head.context(feature.float())

    def _detail_residual(self, context, band, q, image, log_gain, log_noise_scale, level):
        if self.config.recovery != 'detail':
            return None
        batch, _, _, height, width = band.shape
        size = (height, width)
        factor = 2 ** level
        gate = q if self.config.condition_q else torch.ones_like(q)
        scale = band.new_full((batch, 1, height, width), (level - 1) / 2)
        inputs = torch.cat((band.flatten(1, 2) / factor, gate.flatten(1, 2),
                            F.avg_pool2d(image, factor), resize(context, size),
                            resize(log_gain, size), resize(log_noise_scale, size), scale), dim=1)
        return self.recovery_head.local(inputs).reshape_as(band) * factor

    def _low_residual(self, context, low, log_gain, offset):
        if self.config.recovery != 'low':
            return None
        size = low.shape[-2:]
        inputs = torch.cat((low / 8, resize(context, size), resize(log_gain, size),
                            resize(offset, size)), dim=1)
        return 8 * self.recovery_head.local(inputs)


def initialize_from_parent(model, state):
    new_keys = {name for name in model.state_dict()
                if name == 'gate_transition' or name.startswith('recovery_head.')}
    absent = set(model.state_dict()) - set(state)
    unexpected = set(state) - set(model.state_dict())
    if absent != new_keys or unexpected:
        raise ValueError(f'Invalid parent migration: missing={sorted(absent)}, unexpected={sorted(unexpected)}')
    merged = {**model.state_dict(), **state}
    model.load_state_dict(merged, strict=True)
