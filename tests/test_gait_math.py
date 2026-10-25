import pytest
import torch

from doublefeet_rl.gait_math import (
    clearance_target,
    clock,
    foot_phase,
    is_moving,
    sole_rectangle_minimum,
    stance_probability,
    velocity_tracking_score,
    weight_transfer_probe,
    yaw_tracking_cost,
)


def test_alternating_biped_has_double_support_and_no_flight():
    phase = torch.arange(1000) / 1000 + 0.0001
    mapped = foot_phase(phase, torch.full_like(phase, 0.7))
    stance = mapped < 0.5
    torch.testing.assert_close(stance.float().mean(0), torch.tensor([0.7, 0.7]))
    assert stance.any(1).all()
    assert (stance.sum(1) == 2).sum().item() == 400
    torch.testing.assert_close(mapped[:500, 0], mapped[500:, 1], atol=1e-6, rtol=0)


def test_stop_low_speed_and_clearance():
    moving = is_moving(torch.tensor([[0.0, 0, 0], [0.001, 0, 0], [0, 0, 0.01], [0, 0, 0.2]]))
    assert moving.tolist() == [False, True, False, True]
    phase = torch.tensor([[0.25, 0.75]]).repeat(4, 1)
    assert torch.equal(clock(phase, moving)[0], torch.zeros(2))
    target = clearance_target(phase, torch.full((4,), 0.01))
    torch.testing.assert_close(target, torch.tensor([[0.0, 0.01]]).repeat(4, 1))
    contact = stance_probability(torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    torch.testing.assert_close(contact[[0, 2, 4]], torch.full((3,), 0.5), atol=1e-5, rtol=0)
    assert contact[1] > 0.99 and contact[3] < 0.01


def test_anisotropic_velocity_cost_retains_forward_accuracy_and_lateral_bound():
    error = torch.tensor([[0.0, 0.0], [0.03, 0.0], [0.0, 0.03], [0.0, 0.16]])
    score = velocity_tracking_score(error)
    assert score[0] == 1
    assert score[2] > 0.8  # modest weight-transfer velocity is possible
    assert score[1] < 0.11  # standing still for 0.03 m/s command is still costly
    assert score[3] < 0.02  # lateral speed is not unbounded/unpenalized
    torch.testing.assert_close(score, velocity_tracking_score(-error))


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_velocity_tolerance_validation(value):
    with pytest.raises(ValueError):
        velocity_tracking_score(torch.zeros(1, 2), lateral_std=value)


def test_weight_transfer_probe_is_bounded_and_mirrors_after_half_a_cycle():
    from doublefeet_rl.parameters import ACTION_SCALE
    from doublefeet_rl.symmetry import mirror_motors

    phase = torch.arange(1000) / 1000
    duty = torch.full_like(phase, 0.7)
    targets = weight_transfer_probe(phase, duty)
    assert (targets.abs() <= torch.tensor(ACTION_SCALE)).all()
    torch.testing.assert_close(targets[:, 1] + targets[:, 2], torch.zeros(1000))
    torch.testing.assert_close(targets[:, 5] + targets[:, 6], torch.zeros(1000))
    torch.testing.assert_close(
        weight_transfer_probe((phase + 0.5) % 1, duty), mirror_motors(targets), atol=1e-6, rtol=0
    )


def test_rolled_sole_can_have_raised_center_and_zero_corner_clearance():
    roll = torch.tensor([0.0, 0.2, -0.2])
    sizes = torch.tensor([0.110, 0.074])
    edge_height = 0.5 * sizes[1] * roll.sin().abs()
    assert edge_height[1] > 0.007
    minimum = sole_rectangle_minimum(edge_height, torch.zeros(3), roll.sin(), sizes)
    torch.testing.assert_close(minimum, torch.zeros(3))
    torch.testing.assert_close(
        sole_rectangle_minimum(edge_height + 0.006, torch.zeros(3), roll.sin(), sizes),
        torch.full((3,), 0.006),
    )


def test_yaw_cost_matches_mse_in_gait_range_and_does_not_hide_bursts():
    error = torch.tensor([0.0, 0.04, -0.08, 0.16, -0.24, 0.4, 10.0])
    cost = yaw_tracking_cost(error)
    torch.testing.assert_close(cost, torch.tensor([0.0, 0.25, 1.0, 4.0, 9.0, 25.0, 25.0]))
    torch.testing.assert_close(cost, yaw_tracking_cost(-error))
    burst = torch.tensor([0.0, 0.0, 0.0, 0.16])
    constant = torch.full((4,), 0.05)
    # An exponential score prefers this mostly-zero signal despite its worse RMS.
    assert (
        torch.exp(-(burst / 0.08).square()).mean() > torch.exp(-(constant / 0.08).square()).mean()
    )
    assert yaw_tracking_cost(burst).mean() > yaw_tracking_cost(constant).mean()


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_yaw_cost_tolerance_validation(value):
    with pytest.raises(ValueError):
        yaw_tracking_cost(torch.zeros(2), value)


def test_forward_cost_penalises_speed_bursts_at_equal_mean_without_lateral_cost():
    from doublefeet_rl.gait_math import forward_tracking_cost

    # Synthetic illustration, not a claim that a recorded gait has this waveform.
    burst = torch.tensor([0.0, 0.0, 0.0, -0.08])
    constant = torch.full((4,), -0.02)
    torch.testing.assert_close(burst.mean(), constant.mean())
    assert (
        torch.exp(-(burst / 0.02).square()).mean() > torch.exp(-(constant / 0.02).square()).mean()
    )
    assert forward_tracking_cost(burst).mean() > forward_tracking_cost(constant).mean()
    errors = torch.tensor([0.0, 0.015, -0.03, 0.06, -0.09, 0.15, 20.0])
    torch.testing.assert_close(
        forward_tracking_cost(errors), torch.tensor([0.0, 0.25, 1.0, 4.0, 9.0, 25.0, 25.0])
    )
    torch.testing.assert_close(forward_tracking_cost(errors), forward_tracking_cost(-errors))


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf")])
def test_forward_cost_tolerance_validation(value):
    from doublefeet_rl.gait_math import forward_tracking_cost

    with pytest.raises(ValueError):
        forward_tracking_cost(torch.zeros(2), value)
