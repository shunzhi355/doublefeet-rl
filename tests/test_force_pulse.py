from types import SimpleNamespace

import pytest
import torch

from doublefeet_rl.force_pulse import PlanarForcePulse, WorldComForceWriter
from doublefeet_rl.force_hook import PhysicsForcePulseHook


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


def test_foreign_instantaneous_force_is_rejected_even_on_off_ticks_without_consuming_clock():
    composer = SimpleNamespace(active=True)
    robot = SimpleNamespace(body_names=['base_link'], instantaneous_wrench_composer=composer)
    pulse = PlanarForcePulse(1)
    writer = WorldComForceWriter(robot, pulse)
    with pytest.raises(ValueError, match='existing instantaneous'):
        writer.write(1)
    assert pulse.last_step is None and writer.last_submitted_step is None


def test_native_clock_hook_cancels_int32_reset_ids_before_delegate_and_restores_on_error():
    calls, resets = [], []
    composer = SimpleNamespace(active=False,
        set_forces_and_torques_index=lambda **kwargs: calls.append(kwargs['forces'].clone()))
    robot = SimpleNamespace(body_names=['base_link'], instantaneous_wrench_composer=composer,
                            permanent_wrench_composer=SimpleNamespace(active=False))
    pulse = PlanarForcePulse(2)

    class Scene(dict):
        def write_data_to_sim(self):
            return 'written'

    def reset(ids):
        assert ids.dtype == torch.int32
        assert not pulse.remaining[ids].any()
        resets.append(ids.clone())
        return 'reset'

    scene = Scene(robot=robot)
    env = SimpleNamespace(scene=scene, _reset_idx=reset, _sim_step_counter=100,
        physics_dt=.002, num_envs=2, cfg=SimpleNamespace(decimation=10),
        _physics_handles_decimation=False)
    old_write = scene.write_data_to_sim
    pulse.schedule(torch.tensor([0, 1]), torch.tensor([[.5, 0, 0], [0, -.5, 0]]))
    hook = PhysicsForcePulseHook(env, pulse)
    with pytest.raises(RuntimeError, match='end diagnostic'), hook:
        assert scene.write_data_to_sim() == 'written'  # reset-time flush, no physics tick
        assert not calls and pulse.last_step is None
        env._sim_step_counter += 1
        scene.write_data_to_sim()
        assert len(calls) == 1 and pulse.remaining.tolist() == [49, 49]
        assert env._reset_idx(torch.tensor([0], dtype=torch.int32)) == 'reset'
        assert hook.cancelled_active_pulses.tolist() == [1, 0]
        scene.write_data_to_sim()  # reset-related flush must not consume the other world
        assert len(calls) == 1 and pulse.remaining.tolist() == [0, 49]
        env._sim_step_counter += 1
        scene.write_data_to_sim()
        assert not calls[-1][0].any() and calls[-1][1, 0, 1] == -.5
        assert pulse.remaining.tolist() == [0, 48] and hook.reset_calls == 1
        raise RuntimeError('end diagnostic')
    assert scene.write_data_to_sim == old_write and env._reset_idx == reset
    assert not hook.installed and len(resets) == 1
