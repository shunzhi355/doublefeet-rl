"""Free-flight physical Fdt/clearing probe; not locomotion training or qualification."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usd', type=Path, required=True)
    parser.add_argument('--usd-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trace_path = args.output.with_suffix('.npz')
    if args.output.exists() or trace_path.exists():
        parser.error('Fresh diagnostic output and raw-trace paths required')

    import gymnasium as gym
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from tools.train_payload import sha

    assert sha(args.usd) == args.usd_sha256
    torch.set_num_threads(1)
    task = 'DoubleFeet-MemoryRobustWalk-v5'
    cfg, _ = resolve_task_config(task, 'rsl_rl_cfg_entry_point', overrides=[
        'physics=newton_mjwarp', 'env.scene.robot.spawn.usd_path='+str(args.usd.resolve())])
    cfg.scene.num_envs, cfg.seed, cfg.nominal_fraction = 8, 3395, .25
    cfg.scene.robot.init_state.pos = (0., 0., 5.)
    cfg.scene.robot.init_state.rot = (0., 0., math.sin(.35), math.cos(.35))
    cfg.events.reset_base = None
    cfg.events.push_robot = None
    cfg.validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(task=task, status='running', accepted_preflight=False, accepted=False,
        nominal_fraction=cfg.nominal_fraction,
        hardware_qualified=False, no_learning=True, no_policy_loaded=True,
        no_reset_during_measurement=True, usd_sha256=args.usd_sha256,
        force_point='base_link center of mass, no positional torque',
        scope='Eight free-flying articulated robots, yaw0.7rad, total-body COM momentum. '
              'Off25/on50/off50/on1/off49 physics steps at500Hz. '
              'No real-force locomotion, hardware, or recovery claim.')
    arrays = {}
    try:
        with launch_simulation(cfg, {'visualizer': None, 'visualizer_explicit': True}):
            wrapped = gym.make(task, cfg=cfg)
            try:
                env = wrapped.unwrapped
                wrapped.reset()
                assert not env._physics_handles_decimation
                assert math.isclose(env.physics_dt, .002, rel_tol=0, abs_tol=1e-12)
                robot = env.scene['robot']
                base = robot.body_names.index('base_link')
                composer = robot.instantaneous_wrench_composer
                permanent = robot.permanent_wrench_composer
                assert not permanent.active and not composer.active
                mass = robot.data.body_mass.torch.detach().cpu().numpy().astype(np.float64)
                assert mass.shape == (8, 11) and np.all(mass > 0)
                force = torch.tensor([[.5, 0, 0], [-.5, 0, 0], [0, .5, 0], [0, -.5, 0],
                    [0, 0, .5], [0, 0, -.5], [.3, .4, 0], [0, 0, 0]], device=env.device)
                # Never call a root-state/velocity writer after reset. Internal joint forces
                # can change root velocity; only sum(m_i*v_COM_i) tests external impulse.
                arrays = {key: [] for key in ('com_velocity', 'root_velocity', 'height',
                    'expected_force', 'bound_wrench_before_step', 'bound_wrench_after_step',
                    'contact_force', 'composer_active_after_write', 'state0_force_max',
                    'state1_force_max')}
                arrays['com_velocity'].append(robot.data.body_com_lin_vel_w.torch.cpu().numpy().copy())
                arrays['root_velocity'].append(robot.data.root_vel_w.torch.cpu().numpy().copy())
                arrays['height'].append(robot.data.root_link_pos_w.torch[:, 2].cpu().numpy().copy())
                report.update(body_names=robot.body_names, base_body_id=base,
                    gravity_m_s2=list(cfg.sim.gravity), physics_dt_s=env.physics_dt,
                    initial_root_quat_xyzw=robot.data.root_link_quat_w.torch.cpu().tolist(),
                    body_mass_kg=mass.tolist(), full_base_mass_kg=mass[:, base].tolist(),
                    source_sha256=sha(__file__))
                expected_quat = torch.tensor(cfg.scene.robot.init_state.rot, device=env.device)
                torch.testing.assert_close(robot.data.root_link_quat_w.torch,
                    expected_quat.expand(8, 4), rtol=0, atol=1e-6)
                with torch.inference_mode():
                    for tick in range(175):
                        on = 25 <= tick < 75 or tick == 125
                        requested = force if on else torch.zeros_like(force)
                        if on:
                            composer.set_forces_and_torques_index(
                                forces=force[:, None], torques=torch.zeros_like(force[:, None]),
                                body_ids=[base], is_global=True)
                        # During OFF ticks, do not write explicit zeros: the native engine
                        # must clear the previous instantaneous wrench on its own.
                        env._sim_step_counter += 1
                        env.action_manager.apply_action()
                        env.scene.write_data_to_sim()
                        bound = wp.to_torch(robot.data._sim_bind_body_external_wrench)
                        arrays['bound_wrench_before_step'].append(bound.cpu().numpy().copy())
                        arrays['expected_force'].append(requested.cpu().numpy().copy())
                        arrays['composer_active_after_write'].append(composer.active)
                        env.sim.step(render=False)
                        env.scene.update(dt=env.physics_dt)
                        arrays['com_velocity'].append(
                            robot.data.body_com_lin_vel_w.torch.cpu().numpy().copy())
                        arrays['root_velocity'].append(robot.data.root_vel_w.torch.cpu().numpy().copy())
                        arrays['height'].append(
                            robot.data.root_link_pos_w.torch[:, 2].cpu().numpy().copy())
                        arrays['bound_wrench_after_step'].append(bound.cpu().numpy().copy())
                        sensor = env.scene.sensors['contact_forces']
                        arrays['contact_force'].append(
                            wp.to_torch(sensor.contact_view.total_force).cpu().numpy().copy())
                        manager = env.sim.physics_manager
                        for name in ('state0', 'state1'):
                            state = getattr(manager, 'get_state_'+name[-1])()
                            maximum = (0. if state is None
                                       else float(np.abs(state.body_f.numpy()).max()))
                            arrays[name+'_force_max'].append(maximum)
                arrays = {name: np.asarray(rows) for name, rows in arrays.items()}
                arrays['body_mass'] = mass
                assert all(np.isfinite(value).all() for value in arrays.values())
                velocity = arrays['com_velocity'].astype(np.float64)
                momentum = (velocity*mass[None, :, :, None]).sum(2)
                gravity_force = mass.sum(1)[:, None]*np.asarray(cfg.sim.gravity)[None]
                expected_dp = (arrays['expected_force'].astype(np.float64)
                               + gravity_force[None])*env.physics_dt
                actual_dp = np.diff(momentum, axis=0)
                cumulative = momentum[1:]-momentum[0]-np.cumsum(expected_dp, axis=0)
                force_binding = arrays['bound_wrench_before_step'][:, :, :, :3].sum(2)
                torque_binding = arrays['bound_wrench_before_step'][:, :, :, 3:]
                report.update(completed_steps=175,
                    maximum_step_momentum_residual_N_s=float(np.abs(actual_dp-expected_dp).max()),
                    maximum_cumulative_momentum_residual_N_s=float(np.abs(cumulative).max()),
                    actual_external_impulse_N_s=(momentum[-1]-momentum[0]
                        -gravity_force*175*env.physics_dt).tolist(),
                    expected_external_impulse_N_s=(arrays['expected_force'].sum(0)
                        *env.physics_dt).tolist(),
                    maximum_bound_force_error_N=float(np.abs(force_binding
                        -arrays['expected_force']).max()),
                    maximum_bound_torque_N_m=float(np.abs(torque_binding).max()),
                    maximum_contact_force_N=float(np.abs(arrays['contact_force']).max()),
                    minimum_root_height_m=float(arrays['height'].min()),
                    all_composers_inactive_after_write=not bool(
                        arrays['composer_active_after_write'].any()),
                    maximum_poststep_bound_wrench=float(np.abs(
                        arrays['bound_wrench_after_step']).max()),
                    state0_poststep_force_max=float(arrays['state0_force_max'].max()),
                    state1_poststep_force_max=float(arrays['state1_force_max'].max()))
                # Numerical physics probe tolerances, not locomotion acceptance gates.
                assert report['maximum_step_momentum_residual_N_s'] < 5e-5
                assert report['maximum_cumulative_momentum_residual_N_s'] < 1e-4
                assert report['maximum_bound_force_error_N'] < 2e-6
                assert report['maximum_bound_torque_N_m'] < 2e-6
                assert report['maximum_contact_force_N'] == 0.
                assert report['minimum_root_height_m'] > 4.
                assert report['all_composers_inactive_after_write']
                assert report['maximum_poststep_bound_wrench'] == 0.
                assert report['state0_poststep_force_max'] == 0.
                assert report['state1_poststep_force_max'] == 0.
                report.update(status='completed', accepted_preflight=True)
            finally:
                wrapped.close()
    except Exception as exc:
        report.update(status='error', error=repr(exc))
        raise
    finally:
        if arrays:
            with trace_path.open('xb') as stream:
                np.savez_compressed(stream, **{name: np.asarray(value)
                                               for name, value in arrays.items()})
            report['raw_trace'] = dict(path=str(trace_path), sha256=sha(trace_path))
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
