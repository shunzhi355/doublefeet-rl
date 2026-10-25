"""Deployment-side observation packing matching Isaac Lab term-major history.

No sensor drivers are supplied. Inputs must already be time-aligned, in the body
frame, with device-specific attitude converted to projected gravity and gyro in rad/s.
"""

import torch

from doublefeet_rl.parameters import COMMAND_SCALE_V2, HISTORY_LENGTH

TERM_DIMS = (3, 3, 3, 10, 10, 10, 3, 2)


def pack_frame(
    omega, gravity, command, q_relative, q_velocity, previous_action, gait_parameters, gait_clock
):
    """Pack one frame; previous_action must match the checkpoint's contract.

    v0: previous raw network output. v1: (applied filtered target - default)/scale.
    This layout-only helper does not convert between policy versions.
    """
    terms = (
        omega,
        gravity,
        command,
        q_relative,
        q_velocity * 0.05,
        previous_action,
        gait_parameters,
        gait_clock,
    )
    for value, dim in zip(terms, TERM_DIMS, strict=True):
        if value.ndim != 2 or value.shape[-1] != dim:
            raise ValueError(f"Expected batched term [N,{dim}], got {value.shape}")
    return torch.cat(terms, dim=-1)


def pack_frame_v2(
    omega, gravity, command, q_relative, q_velocity, previous_action, gait_parameters, gait_clock
):
    """v2: filtered-action history as in v1, with velocity commands scaled explicitly."""
    frame = pack_frame(
        omega,
        gravity,
        command,
        q_relative,
        q_velocity,
        previous_action,
        gait_parameters,
        gait_clock,
    )
    frame[:, 6:9] *= frame.new_tensor(COMMAND_SCALE_V2)
    return frame


class ObservationHistory:
    """Matches the native per-term oldest→newest buffer, including reset warm-start."""

    def __init__(self, num_envs, device="cpu"):
        self.frames = torch.zeros(num_envs, HISTORY_LENGTH, sum(TERM_DIMS), device=device)
        self.initialized = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.initialized[ids] = False
        self.frames[ids] = 0

    def append(self, frame):
        if frame.shape != self.frames[:, 0].shape:
            raise ValueError("Observation batch shape mismatch")
        self.frames[:, :-1] = self.frames[:, 1:].clone()
        self.frames[:, -1] = frame
        fresh = ~self.initialized
        self.frames[fresh] = frame[fresh, None]
        self.initialized[:] = True
        # Native Isaac Lab flattens history within each term, then concatenates terms.
        return torch.cat([term.flatten(1) for term in self.frames.split(TERM_DIMS, dim=-1)], -1)
