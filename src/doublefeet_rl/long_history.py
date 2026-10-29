"""Opt-in2700-input history: the existing nine terms x50 samples, oldest first.

All inputs are already available to the270-input policy. This is a different
deployment contract, requiring this host packer and its matching task/export.
No new physical sensor or simulator-only domain label enters the actor.
"""

import torch

from doublefeet_rl.action_memory import ActionMemoryHistory
from doublefeet_rl.observations import TERM_DIMS
from doublefeet_rl.privileged_critic import mirror_privileged_critic
from doublefeet_rl.symmetry import mirror_motors, mirror_observation

LONG_HISTORY = 50
LONG_TERM_DIMS = (*TERM_DIMS, 10)
LONG_ACTOR_DIM = sum(LONG_TERM_DIMS)*LONG_HISTORY


def short_history_columns():
    """Old270 coordinates are each term's latest five samples, not the last270."""
    columns, start = [], 0
    for dimension in LONG_TERM_DIMS:
        columns.extend(range(start+(LONG_HISTORY-5)*dimension, start+LONG_HISTORY*dimension))
        start += LONG_HISTORY*dimension
    assert len(columns) == len(set(columns)) == 270 and start == LONG_ACTOR_DIM
    return tuple(columns)


SHORT_COLUMNS = short_history_columns()


def short_history_view(value):
    if value.shape[-1] != LONG_ACTOR_DIM:
        raise ValueError('Expected the2700-input50-frame contract')
    return value[..., list(SHORT_COLUMNS)]


def latest_frame_and_request(value):
    if value.shape[-1] != LONG_ACTOR_DIM:
        raise ValueError('Expected the2700-input50-frame contract')
    latest = [part.reshape(*part.shape[:-1], LONG_HISTORY, d)[..., -1, :]
              for part, d in zip(value.split([d*LONG_HISTORY for d in LONG_TERM_DIMS], -1),
                                 LONG_TERM_DIMS, strict=True)]
    return torch.cat(latest[:-1], -1), latest[-1]


class LongActionMemoryHistory(ActionMemoryHistory):
    """50Hz causal host packing with the same native reset warm-start as v5."""

    def __init__(self, num_envs, device='cpu'):
        super().__init__(num_envs, device)
        self.frames = self.frames.new_zeros(num_envs, LONG_HISTORY, sum(TERM_DIMS))
        self.requests = self.requests.new_zeros(num_envs, LONG_HISTORY, 10)


def mirror_long_observation(value):
    if value.shape[-1] != LONG_ACTOR_DIM:
        raise ValueError('Long-history actor requires2700 values')
    transformed = []
    for index, (part, dimension) in enumerate(zip(
        value.split([d*LONG_HISTORY for d in LONG_TERM_DIMS], -1),
        LONG_TERM_DIMS, strict=True)):
        term = part.reshape(*part.shape[:-1], LONG_HISTORY, dimension)
        if index == 0:
            term = term*term.new_tensor([-1, 1, -1])
        elif index in (1, 2):
            term = term*term.new_tensor([1, -1, 1] if index == 1 else [1, -1, -1])
        elif index in (3, 4, 5, 8):
            term = mirror_motors(term)
        elif index == 7:
            term = term.flip(-1)
        transformed.append(term.flatten(-2))
    return torch.cat(transformed, -1)


def augment_long_mirror(env, obs=None, actions=None):
    """Actor-only mirror prior;208 training/47 evaluation critic layouts stay distinct."""
    del env
    augmented = None
    if obs is not None:
        if set(obs.keys()) != {'policy', 'critic'}:
            raise ValueError('Unexpected observation groups')
        mirrored = obs.clone()
        mirrored['policy'] = mirror_long_observation(obs['policy'])
        critic = obs['critic']
        if critic.shape[-1] not in (47, 208):
            raise ValueError('Long-history mirror requires47 or208 critic values')
        mirrored['critic'] = (mirror_privileged_critic(critic) if critic.shape[-1] == 208
                              else mirror_observation(critic))
        augmented = torch.cat([obs, mirrored], 0)
    controls = torch.cat([actions, mirror_motors(actions)], 0) if actions is not None else None
    return augmented, controls
