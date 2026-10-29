from types import SimpleNamespace

import pytest
import torch

from doublefeet_rl.force_schedule import FirstEpisodeForceHook, FirstEpisodePulses


def test_on_off_schedule_has_exact_times_directions_and_no_reactivation():
    for mode in ('off', 'on'):
        schedule = FirstEpisodePulses(16, mode)
        active = torch.ones(16, dtype=torch.bool)
        active[0] = False
        for step in range(501):
            schedule.before_step(step, active)
        assert [e['policy_step'] for e in schedule.events] == [500]
        assert schedule.events[0]['env_ids'] == list(range(1, 16))
        assert schedule.pulse.remaining.tolist() == ([0]+[50]*6+[0]+[50]*7+[0]
            if mode == 'on' else [0]*16)
        active[1] = False
        schedule.before_step(501, active)
        assert not schedule.pulse.remaining[1] and not schedule.alive[:2].any()
        for tick in range(50):
            schedule.pulse.advance(tick)
        active[:] = True  # a reset episode must never become a new accepted start
        for step in range(502, 1001):
            schedule.before_step(step, active)
        assert not schedule.alive[:2].any()
        assert schedule.events[-1]['env_ids'] == list(range(2, 16))
        assert [e['time_s'] for e in schedule.events] == [10., 20.]
        assert not schedule.pulse.remaining[:2].any()
        if mode == 'on':
            assert schedule.pulse.force[2].tolist() == [0., .5, 0.]
            assert schedule.pulse.force[8].tolist() == [.5, 0., 0.]


def test_actual_reset_hook_marks_first_episode_before_delegate_and_cancels_int32_ids():
    schedule = FirstEpisodePulses(2, 'on')
    composer = SimpleNamespace(active=False, set_forces_and_torques_index=lambda **kwargs: None)
    robot = SimpleNamespace(body_names=['base_link'], instantaneous_wrench_composer=composer,
        permanent_wrench_composer=SimpleNamespace(active=False))

    class Scene(dict):
        def write_data_to_sim(self):
            pass

    def reset(ids):
        assert ids.dtype == torch.int32
        assert not schedule.alive[ids].any() and not schedule.pulse.remaining[ids].any()

    env = SimpleNamespace(scene=Scene(robot=robot),_reset_idx=reset,_sim_step_counter=0,
        physics_dt=.002,num_envs=2,cfg=SimpleNamespace(decimation=10),_physics_handles_decimation=False)
    active = torch.ones(2,dtype=torch.bool)
    for step in range(501):
        schedule.before_step(step,active)
    with FirstEpisodeForceHook(env,schedule) as hook:
        env._sim_step_counter = 1
        env.scene.write_data_to_sim()
        env._reset_idx(torch.tensor([0],dtype=torch.int32))
        assert hook.cancelled_active_pulses.tolist() == [1,0]
        assert schedule.resets[0]['remaining_before'] == [49]
        assert schedule.resets[0]['physics_counter'] == 1
        schedule.before_step(501,active)
        assert schedule.alive.tolist() == [False,True]


def test_schedule_uses_no_random_draws_and_rejects_duplicate_or_invalid_policy_ticks():
    before = torch.get_rng_state().clone()
    schedule = FirstEpisodePulses(2,'off')
    for step in range(1001):
        schedule.before_step(step,torch.ones(2,dtype=torch.bool))
    assert torch.equal(before,torch.get_rng_state())
    with pytest.raises(ValueError,match='Consecutive'):
        schedule.before_step(1000,torch.ones(2,dtype=torch.bool))
    with pytest.raises(ValueError):
        FirstEpisodePulses(17,'on')
