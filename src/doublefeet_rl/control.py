"""Pure Torch action conversion and LX-824 motor-space PD control.

This module has no Isaac Lab dependency. Angles are radians, velocities are
radians/second, and efforts are newton-metres at the output shaft. Inputs must
be finite floating-point values with broadcast-compatible shapes; tensor inputs
must share a device. Value checks are deliberately omitted from these training
hot paths to avoid synchronizing the device with the host on every step.
"""

from __future__ import annotations

import torch

from doublefeet_rl.parameters import NO_LOAD_SPEED as LX824_NO_LOAD_SPEED_RAD_S
from doublefeet_rl.parameters import STALL_TORQUE as LX824_STALL_TORQUE_NM

DEFAULT_KP = 8.0
DEFAULT_KD = 0.15
"""Conservative initial training gains, not measured LX-824 parameters."""


def joint_targets(
    action: torch.Tensor,
    default: torch.Tensor | float,
    scale: torch.Tensor | float,
    lower: torch.Tensor | float,
    upper: torch.Tensor | float,
) -> torch.Tensor:
    """Map normalized actions to joint-position targets without mutating inputs.

    Returns ``clamp(default + scale * clamp(action, -1, 1), lower, upper)``.
    Typically ``action`` is shaped ``(num_envs, num_joints)`` and the remaining
    arguments are scalars or per-joint tensors. Bounds can also be per-environment
    tensors. ``scale`` is in radians per unit action; ``lower <= upper`` is a
    caller precondition. The final bounds take precedence over the default pose.
    """
    target = default + scale * action.clamp(-1.0, 1.0)
    # Convert both bounds so scalar/tensor mixtures work with torch.clamp.
    lower_tensor = torch.as_tensor(lower, dtype=target.dtype, device=target.device)
    upper_tensor = torch.as_tensor(upper, dtype=target.dtype, device=target.device)
    return torch.clamp(target, min=lower_tensor, max=upper_tensor)


def motor_pd_effort(
    target: torch.Tensor,
    position: torch.Tensor,
    velocity: torch.Tensor,
    kp: torch.Tensor | float = DEFAULT_KP,
    kd: torch.Tensor | float = DEFAULT_KD,
    effort_limit: torch.Tensor | float = LX824_STALL_TORQUE_NM,
    velocity_limit: torch.Tensor | float = LX824_NO_LOAD_SPEED_RAD_S,
) -> torch.Tensor:
    """Return applied PD effort under a symmetric linear torque-speed envelope.

    Unclipped demand is ``kp * (target - position) - kd * velocity`` with zero
    desired velocity. Gains and limits may be scalar or broadcastable tensors;
    gains and ``effort_limit`` must be nonnegative, ``velocity_limit`` positive.
    Motoring torque falls from stall torque to zero at no-load speed. Opposing
    (braking) torque remains capped at stall torque, even at external overspeed.
    This approximate model is neither a measured response nor a continuous-duty
    rating. The default gains are conservative initial training choices only.

    The result contains applied effort only. Callers that report computed effort
    should retain the unclipped demand separately. Inputs are never modified.
    """
    effort = kp * (target - position) - kd * velocity
    speed_ratio = velocity / velocity_limit
    upper = effort_limit * (1.0 - speed_ratio).clamp(0.0, 1.0)
    lower = -effort_limit * (1.0 + speed_ratio).clamp(0.0, 1.0)
    return torch.clamp(effort, min=lower, max=upper)
