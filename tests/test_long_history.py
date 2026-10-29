import copy
import importlib.util
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from test_cycle_critic import checkpoint
from tools.learning_rate_checks import assert_exact_tree
from tools.long_history_checkpoint import actor_moment_state, expand_long_history_checkpoint

from doublefeet_rl.action_memory import ActionMemoryHistory, mirror_memory_observation
from doublefeet_rl.command_scaling import mlp_output
from doublefeet_rl.long_history import (
    LONG_ACTOR_DIM,
    LONG_TERM_DIMS,
    SHORT_COLUMNS,
    LongActionMemoryHistory,
    latest_frame_and_request,
    mirror_long_observation,
    short_history_view,
)


def test_every_native_layout_term_keeps_latest_five_frames_through_partial_resets():
    short, long = ActionMemoryHistory(3), LongActionMemoryHistory(3)
    for tick in range(73):
        if tick in (3, 57):
            for history in (short, long):
                history.reset(torch.tensor([1]))
        frame = torch.arange(3*44, dtype=torch.float32).reshape(3, 44)+1000*tick
        request = torch.arange(30, dtype=torch.float32).reshape(3, 10)/5-tick/10
        before = frame.clone(), request.clone()
        a,b = short.append(frame, request), long.append(frame, request)
        assert b.shape == (3, LONG_ACTOR_DIM) and torch.equal(short_history_view(b), a)
        latest, previous = latest_frame_and_request(b)
        assert torch.equal(latest, frame) and torch.equal(previous, request.clamp(-1, 1))
        assert torch.equal(frame, before[0]) and torch.equal(request, before[1])
    with pytest.raises(ValueError):
        short_history_view(torch.zeros(3, 270))


def test_long_mirror_commutes_with_original_contract_and_is_an_involution():
    x = torch.arange(2*LONG_ACTOR_DIM, dtype=torch.float32).reshape(2, -1)/100-25
    before = x.clone()
    mirrored = mirror_long_observation(x)
    assert torch.equal(x, before) and torch.equal(mirror_long_observation(mirrored), x)
    expected = mirror_memory_observation(short_history_view(x))
    assert torch.equal(short_history_view(mirrored), expected)


def test_all_parent_weights_and_adam_coordinates_survive_long_embedding_without_rng_draws():
    old = checkpoint()
    actor_moment_state(old, 270)['exp_avg'] = torch.arange(128*270).reshape(128, 270).float()/1000
    before = copy.deepcopy(old)
    rng = torch.get_rng_state().clone()
    expanded = expand_long_history_checkpoint(old)
    assert_exact_tree(old, before)
    assert torch.equal(rng, torch.get_rng_state())
    assert expanded['actor_state_dict']['mlp.0.weight'].shape == (128, LONG_ACTOR_DIM)
    assert torch.equal(expanded['actor_state_dict']['mlp.0.weight'][:, list(SHORT_COLUMNS)],
                       old['actor_state_dict']['mlp.0.weight'])
    extra = sorted(set(range(LONG_ACTOR_DIM))-set(SHORT_COLUMNS))
    assert not expanded['actor_state_dict']['mlp.0.weight'][:, extra].any()
    for key in ('exp_avg', 'exp_avg_sq'):
        state = actor_moment_state(expanded, LONG_ACTOR_DIM)[key]
        assert not state[:, extra].any()
        assert torch.equal(state[:, list(SHORT_COLUMNS)], actor_moment_state(old, 270)[key])
    generator = torch.Generator().manual_seed(7901)
    x = torch.randn(32, LONG_ACTOR_DIM, dtype=torch.float64, generator=generator)
    previous = {key:value.double() for key,value in old['actor_state_dict'].items()}
    current = {key:value.double() for key,value in expanded['actor_state_dict'].items()}
    torch.testing.assert_close(mlp_output(previous, short_history_view(x)),
                               mlp_output(current, x), rtol=0, atol=1e-12)


def test_missing_or_ambiguous_actor_optimizer_state_is_rejected():
    old = checkpoint()
    old['optimizer_state_dict']['state'].pop(0)
    with pytest.raises(ValueError, match='exactly one'):
        expand_long_history_checkpoint(old)


def test_variance_seed_changes_only_new_adam_variances_and_declared_metadata():
    old = checkpoint()
    actor_moment_state(old, 270)['exp_avg_sq'] = torch.arange(
        1, 128*270+1, dtype=torch.float32).reshape(128, 270)/1000
    before = copy.deepcopy(old)
    zero = expand_long_history_checkpoint(old)
    rng = torch.get_rng_state().clone()
    seeded = expand_long_history_checkpoint(old, actor_variance_seed=True)
    assert torch.equal(rng, torch.get_rng_state())
    assert_exact_tree(old, before)
    assert_exact_tree(zero['actor_state_dict'], seeded['actor_state_dict'])
    assert_exact_tree(zero['critic_state_dict'], seeded['critic_state_dict'])
    assert (zero['optimizer_state_dict']['param_groups']
            == seeded['optimizer_state_dict']['param_groups'])
    actual = actor_moment_state(seeded, LONG_ACTOR_DIM)['exp_avg_sq']
    old_variance = actor_moment_state(old, 270)['exp_avg_sq']
    assert torch.equal(actual[:, list(SHORT_COLUMNS)], old_variance)
    short_start, long_start = 0, 0
    for dimension in LONG_TERM_DIMS:
        for feature in range(dimension):
            values = old_variance[:, short_start+feature:short_start+5*dimension:dimension]
            reference = values.amax(1)
            for lag in (0, 24, 44):
                assert torch.equal(actual[:, long_start+lag*dimension+feature], reference)
        short_start += 5*dimension
        long_start += 50*dimension
    restored = copy.deepcopy(seeded)
    actor_moment_state(restored, LONG_ACTOR_DIM)['exp_avg_sq'] = actor_moment_state(
        zero, LONG_ACTOR_DIM)['exp_avg_sq'].clone()
    restored['infos'] = copy.deepcopy(zero['infos'])
    assert_exact_tree(restored, zero)


def test_aged_zero_moments_increase_initial_adam_step_and_seed_reduces_that_transient():
    changes = []
    for step, variance in ((0, 0.), (500000, 0.), (500000, .01)):
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([parameter], lr=1.5e-5)
        optimizer.state[parameter] = dict(step=torch.tensor(float(step)),
            exp_avg=torch.zeros(1), exp_avg_sq=torch.full((1,), variance))
        parameter.grad = torch.full_like(parameter, .1)
        optimizer.step()
        changes.append(float(parameter.detach().abs()))
    assert changes[1] > 3*changes[0] and changes[2] < changes[0]


def test_long_checkpoint_requires_matching_host_contract_for_actor_only_loading(tmp_path):
    from tools.inference_loading import load_inference_checkpoint

    old = checkpoint()
    value = expand_long_history_checkpoint(old)
    value['infos'] = None
    path = tmp_path/'long.pt'
    torch.save(value, path)
    calls = []
    runner = SimpleNamespace(alg=SimpleNamespace(
        _raw_actor=SimpleNamespace(state_dict=lambda: value['actor_state_dict']),
        _raw_critic=SimpleNamespace(state_dict=lambda: old['critic_state_dict'])),
        load=lambda path, load_cfg: calls.append((path, load_cfg)))
    proof = load_inference_checkpoint(runner, path)
    assert proof['actor_dimension'] == 2700 and proof['training_critic_dimension'] == 208
    assert calls[0][1] == dict(actor=True, critic=False, optimizer=False,
                               iteration=False, rnd=False)
    runner.alg._raw_actor.state_dict = lambda: old['actor_state_dict']
    with pytest.raises(ValueError):
        load_inference_checkpoint(runner, path)
    assert_exact_tree(torch.load(path, weights_only=False), value)


def test_long_export_and_host_history_need_explicit2700_contract():
    from tools.export_actor_checked import actor_module

    value = expand_long_history_checkpoint(checkpoint())
    model = actor_module(value['actor_state_dict'], 'v15_long_history50_2700')
    scripted = torch.jit.script(model)
    x = torch.zeros(1, LONG_ACTOR_DIM)
    torch.testing.assert_close(scripted(x), mlp_output(value['actor_state_dict'], x))
    with pytest.raises(ValueError):
        actor_module(value['actor_state_dict'], 'v5_requested_action_memory_270')


@pytest.mark.skipif(importlib.util.find_spec('isaaclab') is None, reason='Native stack required')
@pytest.mark.parametrize('name,reference', [
    ('LongPrivilegedWalkEnvCfg', 'PrivilegedMemoryWalkEnvCfg'),
    ('LongNominalWalkEnvCfg', 'MemoryNominalWalkEnvCfg'),
    ('LongRobustWalkEnvCfg', 'MemoryRobustWalkEnvCfg'),
    ('LongNominalLineEnvCfg', 'MemoryNominalLineEnvCfg'),
    ('LongRobustLineEnvCfg', 'MemoryRobustLineEnvCfg'),
])
def test_long_configs_change_only_policy_history_and_preserve_every_physical_field(name, reference):
    from doublefeet_rl.tasks import long_history_env_cfg as module

    old, new = getattr(module, reference)(), getattr(module, name)()
    for field in fields(old):
        if field.name != 'observations':
            assert getattr(old, field.name) == getattr(new, field.name), field.name
    assert vars(old.observations.critic) == vars(new.observations.critic)
    assert old.observations.policy.history_length == 5
    assert new.observations.policy.history_length == 50
    a = vars(old.observations.policy)|{'history_length': 50}
    assert a == vars(new.observations.policy)
