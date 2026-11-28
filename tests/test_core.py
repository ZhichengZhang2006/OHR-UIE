import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from ohr.model import OHRSmall,ModelConfig,build_model
from ohr.wavelet import haar_dwt,haar_iwt,decompose,reconstruct,pad_to_multiple
from ohr.losses import compute_loss
from ohr.metrics import paired_metrics,no_reference_metrics
from ohr.runtime import atomic_save,load_checkpoint

torch.set_num_threads(2)

@pytest.mark.parametrize('shape',[(1,3,32,48),(2,3,64,64),(1,3,8,8)])
def test_haar_round_trip_and_energy(shape):
    torch.manual_seed(4);x=torch.randn(shape,dtype=torch.float64)
    low,detail=decompose(x)
    torch.testing.assert_close(reconstruct(low,detail),x,atol=2e-14,rtol=2e-14)
    energy=low.square().sum()+sum(d.square().sum() for d in detail)
    torch.testing.assert_close(energy,x.square().sum(),atol=1e-10,rtol=1e-12)


def test_sign_convention():
    x=torch.tensor([[[[1.,2.],[3.,4.]]]])
    low,d=haar_dwt(x)
    torch.testing.assert_close(low,torch.tensor([[[[5.]]]]))
    torch.testing.assert_close(d.flatten(),torch.tensor([2.,1.,0.]))
    torch.testing.assert_close(haar_iwt(low,d),x)


def test_haar_gradient():
    x=torch.randn(1,1,4,4,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda z:haar_iwt(*haar_dwt(z)),(x,),eps=1e-6,atol=1e-5)


@pytest.mark.parametrize('shape',[(1,3,32,48),(1,3,33,47),(1,3,8,9),(1,3,256,256),(1,3,280,320)])
def test_initial_identity_and_shape(shape):
    model=OHRSmall().eval();x=torch.rand(shape)
    with torch.inference_mode():y=model(x)
    assert y.shape==x.shape
    torch.testing.assert_close(y,x,rtol=0,atol=6e-7)


def test_parameter_count():
    assert sum(p.numel() for p in OHRSmall().parameters())==307149
    assert sum(p.numel() for p in build_model({'name':'legacy'}).parameters())==115230


def test_reliability_is_not_bypassed():
    torch.manual_seed(1);model=OHRSmall().eval();model.set_reliability_strength(1.)
    x=(.4+.03*torch.randn(1,3,64,64)).clamp(0,1)
    with torch.inference_mode():y,aux=model(x,True)
    lx,dx=decompose(x);ly,dy=decompose(y)
    assert sum(d.square().sum() for d in dy)<sum(d.square().sum() for d in dx)
    torch.testing.assert_close(lx,ly,atol=2e-6,rtol=2e-6)
    assert torch.all((aux['q_mean']>=.1)&(aux['q_mean']<=1.))
    assert (y-x).abs().max()>.001


def test_gate_ablation_identity():
    model=OHRSmall(ModelConfig(use_reliability=False)).eval();model.set_reliability_strength(1)
    x=torch.rand(1,3,32,32)
    with torch.inference_mode():y=model(x)
    torch.testing.assert_close(y,x,rtol=0,atol=5e-7)


def test_bounds_and_gradients():
    model=OHRSmall();model.set_reliability_strength(1)
    x=torch.rand(2,3,32,40);target=torch.rand_like(x)
    y,aux=model(x,True);loss,parts=compute_loss(y,target,x,aux,{'name':'proposed'})
    assert torch.isfinite(loss);loss.backward()
    for p in model.parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    assert model.color.weight.grad.abs().sum()>0
    assert model.noise.weight.grad.abs().sum()>0
    assert model.band_head[-1].weight.grad.abs().sum()>0
    assert aux['log_gain'].exp().max()<=4
    assert aux['log_gain'].exp().min()>=.25


def test_accumulation_equivalence():
    torch.manual_seed(3);a=OHRSmall();a.set_reliability_strength(.5);b=copy.deepcopy(a)
    x=torch.rand(3,3,24,32);target=torch.rand_like(x)
    y,aux=a(x,True);loss,_=compute_loss(y,target,x,aux,{});loss.backward()
    for start in [0,2]:
        xx,tt=x[start:start+2],target[start:start+2]
        yy,aa=b(xx,True);ll,_=compute_loss(yy,tt,xx,aa,{})
        (ll*(len(xx)/len(x))).backward()
    for pa,pb in zip(a.parameters(),b.parameters()):
        if pa.grad is not None:torch.testing.assert_close(pa.grad,pb.grad,rtol=2e-4,atol=3e-6)


def test_checkpoint_round_trip(tmp_path):
    model=OHRSmall().eval();model.set_reliability_strength(.7)
    from dataclasses import asdict
    path=tmp_path/'test.pt'
    atomic_save({'model':model.state_dict(),'model_config':asdict(model.config)},path)
    restored,_=load_checkpoint(path)
    x=torch.rand(1,3,32,32)
    with torch.inference_mode():torch.testing.assert_close(restored(x),model(x),rtol=0,atol=0)


def test_metrics_identical():
    x=np.random.default_rng(1).random((32,32,3)).astype(np.float32)
    r=paired_metrics(x,x)
    assert np.isinf(r['psnr_db'])
    assert abs(r['ssim_gaussian11']-1)<1e-10
    assert abs(r['deltae00'])<1e-10
    nr=no_reference_metrics(x)
    assert all(np.isfinite(v) for v in nr.values())


@pytest.mark.parametrize('kwargs',[{'width':81},{'levels':2},{'coefficient_side':255},{'q_floor':1.}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):ModelConfig(**kwargs)


def test_odd_native_backward():
    m=OHRSmall();m.set_reliability_strength(.5)
    x=torch.rand(1,3,31,45);t=torch.rand_like(x)
    y,aux=m(x,True);loss,_=compute_loss(y,t,x,aux,{});loss.backward()
    assert torch.isfinite(loss)

