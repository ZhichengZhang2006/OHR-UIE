"""Fit a bounded residual multiplier on source validation images only."""
import numpy as np
import torch


def features(x, residual):
    spatial = (2, 3)
    return torch.cat([x.mean(spatial), x.std(spatial), residual.mean(spatial),
                      residual.square().mean(spatial).sqrt()], dim=1)


def fit(groups):
    # Each source receives equal mass. Minimize relative MSE with ridge shrinkage.
    f, energy, cross, weights = map(np.concatenate, zip(*groups))
    weights = weights / weights.sum()
    center = weights @ f
    scale = np.sqrt(weights @ ((f - center) ** 2)).clip(.01)
    z = np.column_stack([np.ones(len(f)), (f - center) / scale])
    penalty = np.diag([1e-5] + [.05] * f.shape[1])
    coef = np.linalg.solve(z.T @ ((weights * energy)[:, None] * z) + penalty,
                           z.T @ (weights * cross))
    constant = np.clip((weights @ cross) / max(weights @ energy, 1e-8), 0, 1)
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                constant=float(constant))


def apply(x, y, state):
    residual = y - x
    f = features(x, residual)
    z = (f - f.new_tensor(state['center'])) / f.new_tensor(state['scale'])
    coef = f.new_tensor(state['coef'])
    alpha = (coef[0] + z @ coef[1:]).clamp(0, 1)
    return x + alpha[:, None, None, None] * residual, alpha
