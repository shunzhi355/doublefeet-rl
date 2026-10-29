from types import SimpleNamespace

import pytest
import torch

from doublefeet_rl.force_pulse import PlanarForcePulse, WorldComForceWriter


def test_physics_ticks_deliver50_step_impulse_once_and_clear_without_extra_tick():
    pulse = PlanarForcePulse(3)
    pulse.schedule(torch.tensor([0, 1]), torch.tensor([[.5, 0, 0], [0, -.5, 0]]))
    for tick in range(75):
        value = pulse.advance(tick)
        assert torch.equal(pulse.advance(tick), value)
        assert bool(value.any()) == (tick < 50)
    assert pulse.applied_ticks.tolist() == [50, 50, 0]
    torch.testing.assert_close(pulse.impulse, torch.tensor([[.05, 0, 0], [0, -.05, 0], [0, 0, 0]]))
    pulse.schedule(torch.tensor([2]), torch.tensor([[.3, .4, 0]]), .002)
    assert pulse.advance(75)[2].any() and not pulse.advance(76).any()
    assert pulse.applied_ticks.tolist() == [50, 50, 1]


def test_partial_reset_cancels_only_selected_world_and_preserves_global_clock():
    pulse = PlanarForcePulse(2)
    pulse.schedule(torch.tensor([0, 1]), torch.tensor([[.5, 0, 0], [-.5, 0, 0]]))
    for tick in range(10):
        pulse.advance(tick)
    pulse.reset(torch.tensor([0]))
    for tick in range(10, 51):
        pulse.advance(tick)
    assert pulse.applied_ticks.tolist() == [0, 50]
    assert not pulse.impulse[0].any()
    torch.testing.assert_close(pulse.impulse[1], torch.tensor([-.05, 0, 0]))
    with pytest.raises(ValueError, match='exactly one'):
        pulse.advance(53)


def test_invalid_overlapping_or_unbounded_pulses_are_rejected():
    pulse = PlanarForcePulse(2)
    for force in ([[.51, 0, 0]], [[0, 0, .1]], [[float('nan'), 0, 0]]):
        with pytest.raises(ValueError):
            pulse.schedule(torch.tensor([0]), torch.tensor(force))
    with pytest.raises(ValueError, match='whole2ms'):
        pulse.schedule(torch.tensor([0]), torch.zeros(1, 3), .003)
    pulse.schedule(torch.tensor([0]), torch.tensor([[.5, 0, 0]]))
    with pytest.raises(ValueError, match='active pulse'):
        pulse.schedule(torch.tensor([0]), torch.zeros(1, 3))


def test_writer_targets_world_frame_com_and_never_submits_duplicate_or_off_force():
    calls = []
    composer = SimpleNamespace(active=False,
        set_forces_and_torques_index=lambda **kwargs: calls.append(kwargs))
    robot = SimpleNamespace(body_names=['other', 'base_link'],
                            instantaneous_wrench_composer=composer)
    pulse = PlanarForcePulse(1)
    pulse.schedule(torch.tensor([0]), torch.tensor([[0, .5, 0]]), .002)
    writer = WorldComForceWriter(robot, pulse)
    writer.write(1)
    writer.write(1)
    writer.write(2)
    assert len(calls) == 1 and calls[0]['body_ids'] == [1] and calls[0]['is_global']
    assert calls[0]['forces'].shape == (1, 1, 3) and not calls[0]['torques'].any()
    assert 'positions' not in calls[0]
