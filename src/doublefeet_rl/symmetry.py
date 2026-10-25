"""Soft left/right prior for the zero-default, term-major v1 observation contract.

The CAD is approximately, not perfectly, symmetric. Use actor mirror loss only;
do not assume mirrored transitions have identical value/reward targets.
"""

import torch

from doublefeet_rl.observations import TERM_DIMS

MOTOR_SWAP = (4, 5, 6, 7, 0, 1, 2, 3, 9, 8)
MOTOR_SIGN = (1, -1, -1, 1, 1, -1, -1, 1, -1, -1)


def mirror_motors(value):
    if value.shape[-1] != 10:
        raise ValueError("Expected ten motors in the packaged CAD order")
    return value[..., list(MOTOR_SWAP)] * value.new_tensor(MOTOR_SIGN)


def mirror_observation(value):
    if value.shape[-1] == 220:
        history, dimensions = 5, TERM_DIMS
    elif value.shape[-1] == 47:
        history, dimensions = 1, (*TERM_DIMS, 3)
    else:
        raise ValueError("Only the 220-input actor / 47-input critic layout is supported")
    transformed = []
    for index, (part, dimension) in enumerate(
        zip(value.split([d * history for d in dimensions], dim=-1), dimensions, strict=True)
    ):
        term = part.reshape(*part.shape[:-1], history, dimension)
        if index == 0:  # angular velocity is an axial vector
            term = term * term.new_tensor([-1, 1, -1])
        elif index in (1, 8):  # gravity / privileged linear velocity are polar vectors
            term = term * term.new_tensor([1, -1, 1])
        elif index == 2:  # vx, vy, yaw rate
            term = term * term.new_tensor([1, -1, -1])
        elif index in (3, 4, 5):  # position, velocity, executed filter state
            term = mirror_motors(term)
        elif index == 7:
            term = term.flip(-1)  # right / left phase clocks
        transformed.append(term.flatten(-2))
    return torch.cat(transformed, dim=-1)


def augment_mirror(env, obs=None, actions=None):
    """RSL-RL 5.4 extension API: original batch first, mirrored batch second."""
    del env
    augmented_obs = None
    if obs is not None:
        if set(obs.keys()) != {"policy", "critic"}:
            raise ValueError("Unexpected observation groups: refuse an unverified mirror")
        mirrored = obs.clone()
        for name in obs.keys():
            mirrored[name] = mirror_observation(obs[name])
        augmented_obs = torch.cat([obs, mirrored], dim=0)
    augmented_actions = (
        torch.cat([actions, mirror_motors(actions)], dim=0) if actions is not None else None
    )
    return augmented_obs, augmented_actions
