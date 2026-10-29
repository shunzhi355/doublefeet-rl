"""Zero-embed parent68's270 actor/47 critic into2700/208; retain every Adam state."""

from copy import deepcopy

import torch

from doublefeet_rl.command_scaling import _validate_mlp
from doublefeet_rl.long_history import LONG_ACTOR_DIM, LONG_HISTORY, LONG_TERM_DIMS, SHORT_COLUMNS
from tools.cycle_critic_checkpoint import expand_privileged_checkpoint, resize_critic
from tools.learning_rate_checks import assert_exact_tree


def actor_moment_state(checkpoint, width):
    states = [state for state in checkpoint['optimizer_state_dict']['state'].values()
              if isinstance(state.get('exp_avg'), torch.Tensor)
              and state['exp_avg'].shape == (128, width)]
    if len(states) != 1:
        raise ValueError('Need exactly one populated first-actor-layer Adam state')
    state = states[0]
    if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
        raise ValueError('Unexpected actor Adam fields')
    if state['exp_avg_sq'].shape != (128, width):
        raise ValueError('Unexpected actor Adam variance shape')
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Nonfinite actor Adam state')
    return state


def expand_long_history_checkpoint(original, *, actor_variance_seed=False):
    changed = expand_privileged_checkpoint(original)
    state = actor_moment_state(changed, 270)
    def embed(value):
        expanded = value.new_zeros(128, LONG_ACTOR_DIM)
        expanded[:, list(SHORT_COLUMNS)] = value
        return expanded
    changed['actor_state_dict']['mlp.0.weight'] = embed(
        changed['actor_state_dict']['mlp.0.weight'])
    for key in ('exp_avg', 'exp_avg_sq'):
        state[key] = embed(state[key])
    if actor_variance_seed:
        # New coordinates share the first layer's aged scalar Adam counter. A
        # zero variance at that counter can enlarge early updates. Seed only
        # the NEW coordinates from the old same-feature max over its five lags;
        # retain all original coordinates/counters/groups exactly.
        original_variance = actor_moment_state(original, 270)['exp_avg_sq']
        if (original_variance < 0).any():
            raise ValueError('Actor Adam variances must be nonnegative')
        seeded = original_variance.new_empty(128, LONG_ACTOR_DIM)
        short_start, long_start = 0, 0
        for dimension in LONG_TERM_DIMS:
            block = original_variance[:, short_start:short_start+5*dimension]
            same_feature = block.reshape(128, 5, dimension).amax(1, keepdim=True)
            seeded[:, long_start:long_start+LONG_HISTORY*dimension] = same_feature.expand(
                -1, LONG_HISTORY, -1).flatten(1)
            short_start += 5*dimension
            long_start += LONG_HISTORY*dimension
        seeded[:, list(SHORT_COLUMNS)] = original_variance
        state['exp_avg_sq'] = seeded
    changed['infos'] = dict(changed.get('infos') or {}) | {
        'actor_dimension': LONG_ACTOR_DIM, 'critic_dimension': 208,
        'observation_contract': 'v15_long_history50_2700',
        'history_length': 50, 'policy_rate_hz': 50,
        'actor_embedding': 'Each original term maps to its latest5 of50 samples',
        'new_actor_columns_and_moments_zero_initialized': True,
        'optimizer_state_reset': False,
    }
    if actor_variance_seed:
        changed['infos'].update(new_actor_columns_and_moments_zero_initialized=False,
            new_actor_weights_and_mean_zero_initialized=True,
            actor_new_variance_seed='max_of_same_feature_original5_lags',
            variance_seed_scope='Heuristic initialization, not measured historical moments '
                'for new coordinates; no claim of a validated stability remedy.')
    _validate_mlp(changed['actor_state_dict'], LONG_ACTOR_DIM, 10, True)
    # Undo only the declared coordinate embedding and metadata. This checks all
    # remaining weights, moments, counters, groups and checkpoint fields exactly.
    restored = deepcopy(changed)
    restored['actor_state_dict']['mlp.0.weight'] = restored[
        'actor_state_dict']['mlp.0.weight'][:, list(SHORT_COLUMNS)].clone()
    old_state = actor_moment_state(restored, LONG_ACTOR_DIM)
    for key in ('exp_avg', 'exp_avg_sq'):
        old_state[key] = old_state[key][:, list(SHORT_COLUMNS)].clone()
    restored = resize_critic(restored, 208, 47)
    restored['infos'] = deepcopy(original.get('infos'))
    assert_exact_tree(original, restored)
    return changed
