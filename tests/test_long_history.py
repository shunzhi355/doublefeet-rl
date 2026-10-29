import copy

import pytest
import torch
from test_cycle_critic import checkpoint
from tools.learning_rate_checks import assert_exact_tree
from tools.long_history_checkpoint import actor_moment_state, expand_long_history_checkpoint

from doublefeet_rl.action_memory import ActionMemoryHistory, mirror_memory_observation
from doublefeet_rl.command_scaling import mlp_output
from doublefeet_rl.long_history import (
    LONG_ACTOR_DIM,
    SHORT_COLUMNS,
    LongActionMemoryHistory,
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
