import pytest
import torch
from tools.search_recovery_motion import cem_update, interpolate_motion


def test_search_targets_are_bounded_symmetric_and_finish_at_neutral():
    knots = torch.ones(3, 4, 3)
    for t in (0.0, 1.0, 2.0, 3.0, 4.0, 8.0, 10.0, 12.0, 15.0, 16.0):
        q = interpolate_motion(knots, t)
        assert q.shape == (3, 10)
        assert (
            q.abs() <= torch.tensor([0.95, 1.425, 1.425, 0.95, 0.95, 1.425, 1.425, 0.95, 1.9, 1.9])
        ).all()
        torch.testing.assert_close(q[:, 1], -q[:, 5])
        torch.testing.assert_close(q[:, 2], -q[:, 6])
        if t == 0 or t >= 12:
            assert not q.any()
    with pytest.raises(ValueError):
        interpolate_motion(knots * 2, 1.0)


def test_cem_families_remain_independent_and_noise_bounded():
    population = torch.zeros(2, 48, 4, 3)
    population[0, :8] = 0.8
    population[1, :8] = -0.8
    scores = torch.zeros(2, 48)
    scores[:, :8] = 1.0
    mean, std = cem_update(population, scores, torch.zeros(2, 4, 3), torch.ones(2, 4, 3) * 0.1)
    torch.testing.assert_close(mean[0], torch.full((4, 3), 0.56))
    torch.testing.assert_close(mean[1], torch.full((4, 3), -0.56))
    assert (std >= 0.08).all()
