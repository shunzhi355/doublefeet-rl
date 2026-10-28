"""Privileged reward-memory inputs for the training critic; actor270 is unchanged."""

import torch

from doublefeet_rl.action_memory import mirror_memory_observation
from doublefeet_rl.symmetry import mirror_motors, mirror_observation

CYCLE_STATE_DIM = 51
CYCLE_CRITIC_DIM = 47 + CYCLE_STATE_DIM


def ordered_cycle_state(window):
    """Oldest-to-newest50 errors and fill fraction; copy without advancing reward state."""
    history = torch.roll(window.history, -window.index, dims=0).T
    return torch.cat((history, window.count[:, None].to(history.dtype) / 50), -1)


def critic_cycle_observation(env):
    # ObservationManager determines shapes before RewardManager is constructed.
    # Real reset/step observations read the already-computed reward window.
    manager = getattr(env, "reward_manager", None)
    if manager is None:
        return torch.zeros(env.num_envs, CYCLE_STATE_DIM, device=env.device)
    return ordered_cycle_state(manager.get_term_cfg("cycle_lateral_drift").func.window)


def mirror_cycle_critic(value):
    if value.shape[-1] != CYCLE_CRITIC_DIM:
        raise ValueError("Cycle-state critic requires98 values")
    return torch.cat((mirror_observation(value[..., :47]), -value[..., 47:97],
                      value[..., 97:98]), -1)


def augment_cycle_mirror(env, obs=None, actions=None):
    del env
    augmented = None
    if obs is not None:
        if set(obs.keys()) != {"policy", "critic"}:
            raise ValueError("Unexpected observation groups")
        mirrored = obs.clone()
        mirrored["policy"] = mirror_memory_observation(obs["policy"])
        mirrored["critic"] = mirror_cycle_critic(obs["critic"])
        augmented = torch.cat([obs, mirrored], dim=0)
    controls = torch.cat([actions, mirror_motors(actions)], dim=0) if actions is not None else None
    return augmented, controls
