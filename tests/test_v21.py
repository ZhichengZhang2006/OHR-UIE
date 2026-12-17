import pytest
import torch

from ohr_v2.refine import augment, relative_harm, utility


def test_harm_is_one_sided_and_finite():
    target = torch.zeros(2, 3, 8, 8)
    raw = torch.full_like(target, .25)
    pred = torch.stack([target[0], raw[1] * 2]).requires_grad_()
    penalty = relative_harm(pred, raw, target)
    assert penalty.item() == pytest.approx(.5 * torch.log(torch.tensor(.2501 / .0626)).item())
    penalty.backward()
    assert (pred.grad[0] == 0).all() and (pred.grad[1] > 0).all()
    assert relative_harm(raw, raw, target).item() == 0
    assert torch.isfinite(relative_harm(pred, target, target))


@pytest.mark.parametrize("control", [True, False])
def test_augmentation_is_bounded_and_preserves_labels(control):
    x = torch.full((512, 3, 4, 4), .3)
    target = torch.full_like(x, .8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        y = augment(x, target, control)
    assert y.shape == target.shape
    assert ((0 <= y) & (y <= 1)).all()
    assert (target == .8).all() and (x == .3).all()
    assert (y != x).any() and (y == x).flatten(1).all(1).any()
    if not control:
        # The near-reference branch creates a constant mixture for this fixture.
        assert ((y.flatten(1).std(1) < 1e-6) & (y[:, 0, 0, 0] > .64)).any()


def test_utility_rewards_robustness():
    a = dict(clean=26, noise=23, tail=-2, risk=4)
    assert utility(a) < utility(dict(a, noise=24))
    assert utility(a) < utility(dict(a, risk=3))
    assert utility(a) < utility(dict(a, tail=-1))
