import pytest
import torch

from doublefeet_rl.smoothing import normalized_squared_error, smooth_target


def test_target_filter_bounds_each_physics_step_and_does_not_overshoot():
    target = torch.tensor([[-0.5, 0.5, 0.001]])
    previous = torch.zeros_like(target)
    for _ in range(1000):
        result = smooth_target(target, previous, 0.002, 2.0, 0.05)
        assert (result - previous).abs().max() <= 0.004001
        assert ((result - target).abs() <= (previous - target).abs() + 1e-7).all()
        previous = result
    torch.testing.assert_close(result, target)


def test_target_filter_does_not_mutate_inputs_or_couple_envs():
    target = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
    snapshot = target.clone()
    previous = torch.zeros_like(target)
    result = smooth_target(target, previous, 0.002)
    torch.testing.assert_close(target, snapshot)
    assert previous.count_nonzero() == 0
    torch.testing.assert_close(result[0], -result[1])


def test_normalized_error_has_an_explicit_scale_and_cap():
    torch.testing.assert_close(
        normalized_squared_error(torch.tensor([0.0, 0.01, 0.02, 0.1]), 0.01),
        torch.tensor([0.0, 1.0, 4.0, 4.0]),
    )
    with pytest.raises(ValueError):
        smooth_target(torch.zeros(1), torch.zeros(1), 0.0)
