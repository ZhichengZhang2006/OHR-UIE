"""Check loss equivalence, output-space weighting, and uneven accumulation."""
import pytest
import torch

from ohr.losses import compute_loss as original_loss, robust, ssim_box5_per_image
from tools import minimal_loss


def data():
    generator = torch.Generator().manual_seed(71)
    y = torch.rand(5, 3, 16, 20, generator=generator).requires_grad_()
    t = torch.rand(y.shape, generator=generator)
    return y, t


@pytest.mark.parametrize("mode", ["pixel", "fixed"])
def test_simple_recipes_keep_existing_definitions(mode):
    y, t = data()
    actual, _ = minimal_loss.compute_loss(y, t, y, {}, {"name":"minimal", "mode":mode})
    expected = robust(y-t).mean()
    if mode == "fixed":
        expected = expected + 0.2 * (1 - ssim_box5_per_image(y, t).mean())
    torch.testing.assert_close(actual, expected)


def test_r0_uses_original_loss():
    y, t = data()
    config = {"name":"proposed"}
    actual, _ = minimal_loss.compute_loss(y, t, y, {}, config)
    expected, _ = original_loss(y, t, y, {}, config)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_adaptive_equation_and_scaled_structure(monkeypatch):
    y, t = data()
    config = {"name":"minimal", "mode":"adaptive"}
    loss, stats = minimal_loss.compute_loss(y, t, y, {}, config)
    torch.testing.assert_close(stats["weighted_grad_norm_ratio"], torch.ones(5))
    assert not stats["lambda_value"].requires_grad
    gradient = torch.autograd.grad(loss, y)[0]
    base = minimal_loss.ssim_box5_per_image
    monkeypatch.setattr(minimal_loss, "ssim_box5_per_image", lambda x, ref: 1 - 7*(1-base(x, ref)))
    scaled, _ = minimal_loss.compute_loss(y, t, y, {}, config)
    torch.testing.assert_close(torch.autograd.grad(scaled, y)[0], gradient)


def test_adaptive_uneven_microbatch_matches_full_batch():
    y, t = data()
    config = {"name":"minimal", "mode":"adaptive"}
    full, _ = minimal_loss.compute_loss(y, t, y, {}, config)
    full_gradient = torch.autograd.grad(full, y)[0]
    chunks = [minimal_loss.compute_loss(train, target, train, {}, config)[0] * (len(train)/len(y))
              for train, target in zip(y.split(2), t.split(2))]
    torch.testing.assert_close(torch.autograd.grad(sum(chunks), y)[0], full_gradient)


def test_saturated_output_falls_back_to_pixel_gradient():
    _, t = data()
    y = torch.full_like(t, 1.25, requires_grad=True)
    value, stats = minimal_loss.compute_loss(y, t, y, {}, {"name":"minimal","mode":"adaptive"})
    assert torch.all(stats["lambda_value"] == 0)
    assert torch.all(stats["structure_grad_fallback_fraction"] == 1)
    assert torch.all(torch.autograd.grad(value, y)[0] > 0)

