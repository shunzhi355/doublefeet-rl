from copy import deepcopy

import pytest
import torch

from doublefeet_rl.parent_anchor import ParentActionAnchor


def actor():
    return torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.ELU(),torch.nn.Linear(8,10))


def test_anchor_gradients_match_explicit_combined_loss_before_clipping():
    torch.manual_seed(9)
    model = actor().double()
    teacher = deepcopy(model)
    with torch.no_grad():
        teacher[-1].bias.add_(.2)
    reference = deepcopy(model)
    x = torch.arange(18,dtype=torch.float64).reshape(6,3)/18
    target = torch.zeros(6,10,dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(),lr=.01)
    other = torch.optim.SGD(reference.parameters(),lr=.01)
    with ParentActionAnchor(model,optimizer,coefficient=.05,std=.03,teacher=teacher) as anchor:
        output = model(x)
        mirrored = model(-x)
        original_loss = ((output-target).square().mean()
                         +.5*(mirrored-output.detach()).square().mean())
        optimizer.zero_grad()
        original_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.7)
        optimizer.step()
    prediction = reference(x)
    native = ((prediction-target).square().mean()
              +.5*(reference(-x)-prediction.detach()).square().mean())
    combined = native+.05*((prediction-teacher(x))/.03).square().mean()
    other.zero_grad()
    combined.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(),.7)
    other.step()
    for actual,expected in zip(model.parameters(),reference.parameters(),strict=True):
        torch.testing.assert_close(actual,expected,atol=1e-14,rtol=1e-14)
    assert anchor.applied==1 and anchor.forward_calls==2 and anchor.mean_normalized_mse>0
    assert 'zero_grad' not in optimizer.__dict__
    assert all(p.grad is None and not p.requires_grad for p in anchor.teacher.parameters())


def test_zero_anchor_is_bit_exact_to_native_adam_updates_and_rng():
    torch.manual_seed(17)
    model = actor()
    reference = deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(),lr=1.5e-5)
    other = torch.optim.Adam(reference.parameters(),lr=1.5e-5)
    x = torch.arange(18,dtype=torch.float32).reshape(6,3)/18
    rng = torch.get_rng_state().clone()
    with ParentActionAnchor(model,optimizer,coefficient=0.,std=.03):
        for _ in range(3):
            loss = model(x).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    for _ in range(3):
        loss = reference(x).square().mean()
        other.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
        other.step()
    assert torch.equal(rng,torch.get_rng_state())
    for actual,expected in zip(model.parameters(),reference.parameters(),strict=True):
        assert torch.equal(actual,expected)
    for key,state in optimizer.state_dict()['state'].items():
        assert all(torch.equal(value,other.state_dict()['state'][key][name])
                   for name,value in state.items())


def test_anchor_restores_native_interfaces_when_minibatch_raises():
    model = actor()
    optimizer = torch.optim.Adam(model.parameters())
    with pytest.raises(RuntimeError,match='expected failure'):
        with ParentActionAnchor(model,optimizer,coefficient=.05,std=.03):
            model(torch.zeros(2,3))
            raise RuntimeError('expected failure')
    assert 'zero_grad' not in optimizer.__dict__ and not model._forward_hooks
