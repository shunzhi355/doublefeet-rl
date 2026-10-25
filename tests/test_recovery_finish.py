import pytest
import torch
from tools.search_recovery_finish import finish_targets


def test_finish_interpolation_is_continuous_bounded_and_neutral_after_eight_seconds():
    initial = torch.full((2, 10), 0.3)
    knots = torch.tensor([0.8, -0.4, 0.2])[None, :, None].repeat(2, 1, 10)
    for t, expected in (
        (0, 0.3),
        (0.5, 0.55),
        (1, 0.8),
        (2, 0.2),
        (3, -0.4),
        (5, 0.2),
        (6.5, 0.1),
        (8, 0),
        (15, 0),
    ):
        result = finish_targets(knots, initial, torch.full((2,), float(t)))
        torch.testing.assert_close(result, torch.full_like(initial, expected))
        assert (result.abs() <= 1).all()
    assert torch.equal(finish_targets(knots, initial, torch.zeros(2)), initial)
    with pytest.raises(ValueError):
        finish_targets(knots * 2, initial, torch.zeros(2))
