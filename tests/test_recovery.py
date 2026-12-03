import torch
import pytest

from ohr.model import build_model
from ohr.recovery import initialize_from_parent, soft_reliability
from tools.recovery_diagnose import error_bands
from tools.train_recovery import cosine, optimizer_for, set_schedule


@pytest.mark.parametrize('head,soft', [('none', True), ('detail', False), ('detail', True), ('low', False)])
def test_parent_exact_and_aux(head, soft):
    baseline = build_model({'name': 'ohr_small', 'coefficient_side': 32}).eval()
    baseline.set_reliability_strength(1.)
    torch.nn.init.normal_(baseline.color.weight, std=.015)
    torch.nn.init.normal_(baseline.band_head[-1].weight, std=.015)
    model = build_model({'name': 'ohr_recovery', 'recovery': head, 'soft_gate': soft, 'coefficient_side': 32}).eval()
    initialize_from_parent(model, baseline.state_dict())
    raw = torch.rand(1, 3, 29, 44)
    with torch.no_grad():
        old = baseline(raw)
        result, aux = model(raw, return_aux=True, spatial=True)
    torch.testing.assert_close(result, old, rtol=0, atol=0)
    assert [v.shape for v in aux['q_fields']] == [(1, 3, 3, 16, 24), (1, 3, 3, 8, 12), (1, 3, 3, 4, 6)]
    assert aux['residual_energy'].count_nonzero() == 0
    assert aux['low_energy'].count_nonzero() == 0
    if head == 'detail':
        assert sum(p.numel() for p in model.parameters()) == 312030
    if head == 'low':
        assert sum(p.numel() for p in model.parameters()) == 311224


def test_soft_gate_and_transition_gradient(tmp_path):
    energy = torch.linspace(0, 1, steps=64).requires_grad_()
    noise = torch.full_like(energy, .03)
    rho = torch.zeros_like(energy)
    q = soft_reliability(energy, noise, rho, .1)
    assert q.min() >= .1 and q.max() < 1
    assert q.diff().min() > 0
    assert torch.all(soft_reliability(energy[1:], 2*noise[1:], rho[1:], .1) < q[1:])
    q.sum().backward()
    assert torch.isfinite(energy.grad).all()
    model = build_model({'name': 'ohr_recovery', 'soft_gate': True})
    hard = model._reliability_gate(energy, noise, rho)
    torch.testing.assert_close(hard, build_model()._reliability_gate(energy, noise, rho), rtol=0, atol=0)
    model.set_gate_transition(1)
    torch.testing.assert_close(model._reliability_gate(energy, noise, rho), q, rtol=0, atol=0)
    path = tmp_path / 'restore.pt'
    torch.save(model.state_dict(), path)
    new = build_model({'name': 'ohr_recovery', 'soft_gate': True})
    new.load_state_dict(torch.load(path, weights_only=True))
    assert new.gate_transition.item() == 1


@pytest.mark.parametrize('head', ['detail', 'low'])
def test_recovery_head_gradient_and_split(head):
    model = build_model({'name': 'ohr_recovery', 'recovery': head, 'coefficient_side': 32})
    x = torch.rand(2, 3, 32, 48)
    (model(x) - torch.rand_like(x)).square().mean().backward()
    gradient = model.recovery_head.local[-1].weight.grad
    assert gradient.isfinite().all() and gradient.count_nonzero() > 0
    tc = {'base_lr': 1e-5, 'base_min_lr': 1e-6, 'head_lr': 1e-4, 'head_min_lr': 1e-5,
          'epochs': 24, 'weight_decay': .001}
    optimizer = optimizer_for(model, tc, False)
    assert len(optimizer.param_groups) == 2
    assert len({id(p) for g in optimizer.param_groups for p in g['params']}) == len(list(model.parameters()))
    assert set_schedule(model, optimizer, tc, 24, False, False) == 1
    assert [g['lr'] for g in optimizer.param_groups] == [1e-6, 1e-5]
    assert cosine(.001, 4e-5, 0, 61) == .001


def test_haar_energy_and_migration_check():
    x = torch.randn(2, 3, 32, 64)
    y = torch.randn_like(x)
    torch.testing.assert_close(error_bands(x, y).sum(1), (x-y).square().flatten(1).sum(1))
    parent = build_model().state_dict()
    del parent['noise.bias']
    model = build_model({'name': 'ohr_recovery', 'recovery': 'detail'})
    with pytest.raises(ValueError, match='noise.bias'):
        initialize_from_parent(model, parent)
