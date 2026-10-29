import copy
import importlib.util
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from test_cycle_critic import checkpoint
from tools.cycle_critic_checkpoint import expand_privileged_checkpoint, moment_state, resize_critic
from tools.learning_rate_checks import assert_exact_tree

from doublefeet_rl.command_scaling import mlp_output
from doublefeet_rl.privileged_critic import (
    critic_contact,
    critic_cycle_summary,
    critic_domain,
    encode_contact,
    encode_domain,
    mirror_privileged_critic,
)


def raw_domain():
    return dict(inertia=torch.eye(3).repeat(3, 1, 1)*.005,
        mass=torch.full((3,), 1.3), mu=torch.full((3,), .8),
        stiffness=torch.full((3, 10), 8.), damping=torch.full((3, 10), .15),
        motor_effort_limit=torch.full((3, 10), 1.6671305),
        motor_velocity_limit=torch.full((3, 10), 5.235987756),
        action_delay=torch.tensor([0, 1, 0]), measurement_delays=torch.arange(12).reshape(3, 4)%2)


def test_normalized_actual_domain_order_and_no_mutation():
    raw = raw_domain()
    raw['inertia'][:, 0, 1] = -.0005
    raw['inertia'][:, 0, 2] = .00025
    raw['inertia'][:, 1, 2] = .00075
    before = copy.deepcopy(raw)
    rng = torch.get_rng_state().clone()
    x = encode_domain(raw)
    assert x.shape == (3, 53)
    torch.testing.assert_close(x[:, :6], torch.tensor([[1, 1, 1, -.1, .05, .15]]*3))
    assert not x[:, 6:48].any()
    assert torch.equal(x[:, 48], raw['action_delay'].float())
    assert torch.equal(x[:, 49:], raw['measurement_delays'].float())
    assert_exact_tree(before, raw)
    assert torch.equal(rng, torch.get_rng_state())


def test_contact_state_uses_height_corner_clearance_and_actual_load():
    raw = dict(height=torch.tensor([.18127281, .19127281]),
        minimum_clearance=torch.tensor([[0., .004], [.002, -.001]]),
        foot_force=torch.tensor([[18., 0.], [9., 9.]]))
    x = encode_contact(raw)
    assert x.shape == (2, 5)
    torch.testing.assert_close(x, torch.tensor([[0., 0., .4, .9, 0.],
                                               [1., .2, -.1, .45, .45]]), atol=1e-6, rtol=0)


def test_bootstrap_does_not_touch_unconstructed_managers():
    env = SimpleNamespace(num_envs=3, device='cpu')
    for function, width in ((critic_domain, 53), (critic_contact, 5), (critic_cycle_summary, 2)):
        assert function(env).shape == (3, width) and not function(env).any()


def test_mirror_domain_tensor_motor_parameters_contacts_and_history_is_involution():
    x = torch.arange(2*208, dtype=torch.float32).reshape(2, 208)-100
    before = x.clone()
    y = mirror_privileged_critic(x)
    assert torch.equal(x, before) and torch.equal(mirror_privileged_critic(y), x)
    assert torch.equal(y[:, 150:156], x[:, 150:156]*torch.tensor([1, 1, 1, -1, 1, -1]))
    assert torch.equal(y[:, 203:], x[:, [203, 205, 204, 207, 206]])
    assert torch.equal(y[:, 148], -x[:, 148]) and torch.equal(y[:, 149], x[:, 149])
    with pytest.raises(ValueError):
        mirror_privileged_critic(torch.zeros(2, 98))


def test_zero_embedding_keeps_actor_all_old_value_outputs_and_adam_state():
    old = checkpoint()
    old_copy = copy.deepcopy(old)
    rng = torch.get_rng_state().clone()
    new = expand_privileged_checkpoint(old)
    assert_exact_tree(old, old_copy)
    assert_exact_tree(old['actor_state_dict'], new['actor_state_dict'])
    assert torch.equal(rng, torch.get_rng_state())
    weight = new['critic_state_dict']['mlp.0.weight']
    assert weight.shape == (128, 208) and not weight[:, 47:].any()
    state = moment_state(new, 208)
    for key in ('exp_avg', 'exp_avg_sq'):
        assert torch.equal(state[key][:, :47], moment_state(old, 47)[key])
        assert not state[key][:, 47:].any()
    restored = resize_critic(new, 208, 47)
    restored['infos'] = old['infos']
    assert_exact_tree(restored, old)
    generator = torch.Generator().manual_seed(7701)
    inputs = torch.randn(16, 208, dtype=torch.float64, generator=generator)
    a = {k: v.double() for k, v in old['critic_state_dict'].items()}
    b = {k: v.double() for k, v in new['critic_state_dict'].items()}
    torch.testing.assert_close(
        mlp_output(a, inputs[:, :47]), mlp_output(b, inputs), atol=1e-12, rtol=0
    )


def test_actor_only_inference_retains_full208_checkpoint(tmp_path):
    from tools.inference_loading import load_inference_checkpoint

    old = checkpoint()
    new = expand_privileged_checkpoint(old)
    new['critic_state_dict']['mlp.0.weight'][:, 47:] = .2
    new['infos'] = None  # Native RSL terminal save does not preserve optional infos.
    path = tmp_path/'full208.pt'
    torch.save(new, path)
    calls = []
    runner = SimpleNamespace(alg=SimpleNamespace(
        _raw_actor=SimpleNamespace(state_dict=lambda: old['actor_state_dict']),
        _raw_critic=SimpleNamespace(state_dict=lambda: old['critic_state_dict'])),
        load=lambda path, load_cfg: calls.append((path, load_cfg)))
    result = load_inference_checkpoint(runner, path)
    assert result['training_critic_dimension'] == 208 and result['actor_only']
    assert calls[0][1] == dict(actor=True, critic=False, optimizer=False,
                               iteration=False, rnd=False)
    assert_exact_tree(torch.load(path, weights_only=False), new)


@pytest.mark.skipif(importlib.util.find_spec('isaaclab') is None, reason='Native stack required')
def test_v14_changes_critic_and_mirror_only_and_requests_have_own_history():
    from doublefeet_rl.tasks.cycle_critic_env_cfg import CycleStateMemoryWalkEnvCfg
    from doublefeet_rl.tasks.privileged_critic_env_cfg import PrivilegedMemoryWalkEnvCfg

    old, new = CycleStateMemoryWalkEnvCfg(), PrivilegedMemoryWalkEnvCfg()
    for field in fields(old):
        if field.name != 'observations':
            assert getattr(old, field.name) == getattr(new, field.name), field.name
    assert vars(old.observations.policy) == vars(new.observations.policy)
    assert new.observations.critic.history_length is None
    assert new.observations.critic.requested_actions.history_length == 5
    assert new.observations.critic.cycle_state.history_length == 0
