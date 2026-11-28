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

