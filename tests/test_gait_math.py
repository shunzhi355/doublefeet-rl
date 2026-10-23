import torch

from doublefeet_rl.gait_math import (
    clearance_target,
    clock,
    foot_phase,
    is_moving,
    stance_probability,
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
