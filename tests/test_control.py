"""Standalone controller tests: only Torch and pytest are required."""

import pytest
import torch

from doublefeet_rl.control import (
    DEFAULT_KD,
    DEFAULT_KP,
    LX824_NO_LOAD_SPEED_RAD_S,
    LX824_STALL_TORQUE_NM,
    joint_targets,
    motor_pd_effort,
)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_motoring_envelope_both_signs(direction):
    velocity = (
        direction
        * LX824_NO_LOAD_SPEED_RAD_S
        * torch.tensor([0.0, 0.25, 0.5, 1.0, 1.2, 3.0], dtype=torch.float64)
    )
    effort = motor_pd_effort(
        torch.full_like(velocity, direction * 100.0),
        torch.zeros_like(velocity),
        velocity,
    )
    expected = (
        direction
        * LX824_STALL_TORQUE_NM
        * torch.tensor([1.0, 0.75, 0.5, 0.0, 0.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(effort, expected)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_braking_is_stall_capped_even_at_external_overspeed(direction):
    velocity = direction * LX824_NO_LOAD_SPEED_RAD_S * torch.tensor([0.0, 0.5, 1.0, 1.2, 3.0])
    effort = motor_pd_effort(
        torch.full_like(velocity, -direction * 100.0),
        torch.zeros_like(velocity),
        velocity,
    )
    torch.testing.assert_close(
        effort, torch.full_like(velocity, -direction * LX824_STALL_TORQUE_NM)
    )


def test_unsaturated_pd_uses_configurable_gains_without_amplification():
    target = torch.tensor([[0.06, -0.06]])
    position = torch.tensor([[0.01, -0.01]])
    velocity = torch.tensor([[0.2, -0.2]])
    torch.testing.assert_close(
        motor_pd_effort(target, position, velocity), torch.tensor([[0.37, -0.37]])
    )
    torch.testing.assert_close(
        motor_pd_effort(target, position, velocity, kp=2.0, kd=0.25),
        torch.tensor([[0.05, -0.05]]),
    )


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_damping_opposes_overspeed_without_position_error(direction):
    position = torch.zeros(1)
    velocity = torch.tensor([direction * 2.0 * LX824_NO_LOAD_SPEED_RAD_S])
    effort = motor_pd_effort(position, position, velocity)
    torch.testing.assert_close(effort, -DEFAULT_KD * velocity)
    assert torch.all(effort * velocity < 0)


def test_motor_parameters_broadcast_across_environments():
    position = torch.zeros(2, 3, dtype=torch.float64)
    target = torch.tensor([[10.0, 10.0, 0.05], [-10.0, -10.0, -0.05]], dtype=position.dtype)
    velocity = torch.tensor([[0.0, 2.0, 0.2], [0.0, -2.0, -0.2]], dtype=position.dtype)
    snapshots = [value.clone() for value in (target, position, velocity)]
    effort = motor_pd_effort(
        target,
        position,
        velocity,
        kp=torch.tensor([8.0, 4.0, 2.0], dtype=position.dtype),
        kd=torch.tensor([0.15, 0.2, 0.25], dtype=position.dtype),
        effort_limit=torch.tensor([1.0, 2.0, 3.0], dtype=position.dtype),
        velocity_limit=torch.tensor([2.0, 4.0, 8.0], dtype=position.dtype),
    )
    torch.testing.assert_close(
        effort, torch.tensor([[1.0, 1.0, 0.05], [-1.0, -1.0, -0.05]], dtype=position.dtype)
    )
    for value, snapshot in zip((target, position, velocity), snapshots, strict=True):
        torch.testing.assert_close(value, snapshot)


def test_lx824_defaults_are_documented_training_parameters():
    assert LX824_STALL_TORQUE_NM == 1.6671305
    assert LX824_NO_LOAD_SPEED_RAD_S == 5.235987756
    assert DEFAULT_KP == 8.0
    assert DEFAULT_KD == 0.15


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_targets_clip_normalized_actions_before_scaling(dtype):
    action = torch.tensor([[-100.0, -1.0, -0.5, 0.0, 0.5, 1.0, 100.0]], dtype=dtype)
    snapshot = action.clone()
    target = joint_targets(action, default=0.1, scale=0.2, lower=-2.0, upper=2.0)
    torch.testing.assert_close(
        target, torch.tensor([[-0.1, -0.1, 0.0, 0.1, 0.2, 0.3, 0.3]], dtype=dtype)
    )
    torch.testing.assert_close(action, snapshot)
    assert target.dtype == dtype
    assert target.device == action.device


def test_joint_targets_enforce_final_joint_limits_with_batched_parameters():
    action = torch.tensor([[2.0, -2.0, 0.5], [-0.5, 0.5, -0.5]])
    default = torch.tensor([0.1, -0.2, 0.3])
    scale = torch.tensor([0.5, 0.4, 0.2])
    lower = torch.tensor([[-0.2, -0.5, 0.1], [-0.1, -0.4, 0.25]])
    upper = torch.tensor([[0.4, 0.1, 0.35], [0.4, 0.1, 0.5]])
    values = (action, default, scale, lower, upper)
    snapshots = [value.clone() for value in values]
    target = joint_targets(*values)
    torch.testing.assert_close(target, torch.tensor([[0.4, -0.5, 0.35], [-0.1, 0.0, 0.25]]))
    assert torch.all(target >= lower)
    assert torch.all(target <= upper)
    for value, snapshot in zip(values, snapshots, strict=True):
        torch.testing.assert_close(value, snapshot)


def test_joint_limits_take_precedence_over_default_even_with_zero_scale():
    target = joint_targets(
        torch.tensor([[0.0, 10.0, -10.0]]),
        default=torch.tensor([2.0, -2.0, 0.3]),
        scale=0.0,
        lower=-0.5,
        upper=torch.tensor([0.5, 0.5, 0.5]),
    )
    torch.testing.assert_close(target, torch.tensor([[0.5, -0.5, 0.3]]))


def test_joint_targets_support_negative_scale_and_scalar_upper_bound():
    target = joint_targets(
        torch.tensor([[-2.0, 2.0]]),
        default=0.0,
        scale=-0.25,
        lower=torch.tensor([-0.2, -0.2]),
        upper=0.2,
    )
    torch.testing.assert_close(target, torch.tensor([[0.2, -0.2]]))


def test_extreme_finite_actions_stay_bounded():
    limit = torch.finfo(torch.float32).max
    target = joint_targets(
        torch.tensor([[-limit, limit]]), default=0.0, scale=0.4, lower=-0.3, upper=0.3
    )
    torch.testing.assert_close(target, torch.tensor([[-0.3, 0.3]]))
    assert torch.all(torch.isfinite(target))
