import importlib.util
from types import SimpleNamespace

import pytest
import torch

from doublefeet_rl.real_force import BoundedForceController, normalized_yaw_cost


def fake_env():
    composer = SimpleNamespace(active=False, set_forces_and_torques_index=lambda **kwargs: None)
    robot = SimpleNamespace(body_names=['base_link'], instantaneous_wrench_composer=composer,
                            permanent_wrench_composer=SimpleNamespace(active=False))

    class Scene(dict):
        def write_data_to_sim(self):
            pass

    return SimpleNamespace(scene=Scene(robot=robot), _reset_idx=lambda ids: None,
        _sim_step_counter=0, physics_dt=.002, num_envs=2, device='cpu',
        cfg=SimpleNamespace(decimation=10,force_receipt_directory=''),
        _physics_handles_decimation=False)


def test_lazy_controller_preserves_construction_rng_nominal_world_and_exact_pulse_ledger():
    env = fake_env()
    original_write, original_reset = env.scene.write_data_to_sim, env._reset_idx
    before = torch.get_rng_state().clone()
    controller = BoundedForceController(env,capture=True)
    assert controller.hook is None and torch.equal(before,torch.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(84)
        controller.schedule(torch.arange(2),torch.tensor([True,False]))
    requested = controller.pulse.force.clone()
    assert not requested[0].any() and 0 < requested[1].norm() <= .5
    for tick in range(1,61):
        env._sim_step_counter = tick
        env.scene.write_data_to_sim()
    assert controller.submitted_ticks.tolist() == [0,50]
    torch.testing.assert_close(controller.submitted_impulse,requested*.1)
    assert controller.scheduled.tolist() == [0,1]
    assert controller.events[0]['first_physics_counter'] == 1
    controller.close()
    assert env.scene.write_data_to_sim == original_write and env._reset_idx == original_reset
    controller.close()


def test_reset_cancels_only_selected_pulse_without_erasing_cumulative_submitted_evidence():
    env = fake_env()
    controller = BoundedForceController(env,capture=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(85)
        controller.schedule(torch.arange(2),torch.zeros(2,dtype=torch.bool))
    for tick in range(1,11):
        env._sim_step_counter = tick
        env.scene.write_data_to_sim()
    env._reset_idx(torch.tensor([0],dtype=torch.int32))
    controller.reset(torch.tensor([0]))  # native event-manager reset follows the hook
    for tick in range(11,51):
        env._sim_step_counter = tick
        env.scene.write_data_to_sim()
    assert controller.submitted_ticks.tolist() == [10,50]
    assert controller.hook.cancelled_active_pulses.tolist() == [1,0]
    assert controller.resets[0]['remaining_before'] == [40]
    assert not controller.pulse.remaining.any()
    controller.close()


def test_normalized_yaw_cost_matches_rms_units_and_caps_outliers_without_hiding_nonfinite():
    error = torch.tensor([0.,.06,-.12,.6,float('nan')])
    result = normalized_yaw_cost(error)
    torch.testing.assert_close(result[:4],torch.tensor([0.,1.,4.,25.]))
    assert result[-1].isnan()
    with pytest.raises(ValueError):
        normalized_yaw_cost(error,scale=0)


@pytest.mark.skipif(importlib.util.find_spec('isaaclab') is None,reason='Native stack required')
def test_force_task_preserves_all_old_fields_except_declared_events_reward_and_receipt_options():
    from doublefeet_rl.tasks.cycle_drift_env_cfg import CycleDriftMemoryWalkEnvCfg
    from doublefeet_rl.tasks.real_force_env_cfg import RealForceCycleWalkEnvCfg

    old,new = CycleDriftMemoryWalkEnvCfg(),RealForceCycleWalkEnvCfg()
    for name,value in vars(old).items():
        if name not in ('events','rewards'):
            assert getattr(new,name) == value,name
    for name,value in vars(old.events).items():
        if name != 'push_robot':
            assert getattr(new.events,name) == value,name
    assert new.events.push_robot is None
    assert new.events.real_force.interval_range_s == (5.,10.)
    assert new.events.real_force.params == dict(force_max=.5,duration_s=.1)
    for name,value in vars(old.rewards).items():
        assert getattr(new.rewards,name) == value,name
    assert new.rewards.normalized_body_yaw.weight == -.5
    assert new.rewards.normalized_body_yaw.params['scale'] == .06
