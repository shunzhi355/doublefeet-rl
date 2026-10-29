"""Native512-world12s no-learning force/load/reward/optimizer preflight."""

import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--override', action='append', default=[])
    parser.add_argument('--uniform-yaw-weight',type=float,choices=(-.5,0.),default=-.5)
    parser.add_argument('--task',choices=('DoubleFeet-RealForceCycleWalk-v16',
        'DoubleFeet-ParentAnchoredRealForceWalk-v17'),default='DoubleFeet-RealForceCycleWalk-v16')
    args = parser.parse_args()
    trace = args.output.with_suffix('.npz')
    if (args.output.exists() or trace.exists() or args.output.with_name('loaded_before.pt').exists()
            or args.output.with_name('loaded_after.pt').exists()):
        parser.error('Fresh preflight JSON/NPZ paths required')

    import gymnasium as gym
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from tools.audit_feedback_timing import snapshot_feedback_initial
    from tools.batched_payload_properties import read_batched_properties
    from tools.exploration_checks import audit_native_exploration03
    from tools.learning_rate_checks import assert_exact_tree, validate_fixed_runner_lr
    from tools.train_payload import sha

    torch.set_num_threads(1)
    assert sha(args.checkpoint) == args.checkpoint_sha256
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg, agent = resolve_task_config(args.task, 'rsl_rl_cfg_entry_point',
        overrides=['physics=newton_mjwarp', *args.override])
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    cfg.scene.num_envs, cfg.seed = 512, 3295
    cfg.force_capture = True
    receipt_directory = Path(__file__).resolve().parents[1]/'outputs/force_preflight_receipts'
    assert not receipt_directory.exists()
    cfg.force_receipt_directory = str(receipt_directory)
    assert cfg.rewards.cycle_lateral_drift.weight == -1.
    assert cfg.rewards.normalized_body_yaw.weight==args.uniform_yaw_weight
    assert cfg.rewards.yaw_error.weight==-5.
    assert cfg.rewards.yaw_error.params['tolerance']==.06
    assert cfg.rewards.yaw_error.params['extra_fraction']==.1
    assert cfg.events.push_robot is None and cfg.episode_length_s >= 12
    assert agent.num_steps_per_env == 48 and agent.algorithm.learning_rate == 1.5e-5
    report = dict(status='initializing', accepted_preflight=False, no_learning=True,
        accepted=False, hardware_qualified=False, checkpoint_sha256=args.checkpoint_sha256,
        actor_dimension=270, critic_dimension=47, policy_ticks=600, physics_dt_s=.002,
        uniform_yaw_weight=args.uniform_yaw_weight,training_task=args.task,
        existing_yaw_weight=-5.,existing_yaw_tolerance=.06,existing_support_fraction=.1,
        scope='12s no-learning force and original-parameter preflight; not policy qualification.')
    arrays = {key:[] for key in ('clock', 'requested_force', 'bound_force', 'other_force_max',
        'torque_max', 'post_wrench_max', 'remaining', 'yaw_error', 'yaw_weighted_cost',
        'motor_effort', 'motor_effort_limit', 'joint_velocity')}
    try:
        with launch_simulation(cfg, {'visualizer':None, 'visualizer_explicit':True}):
            wrapped = RslRlVecEnvWrapper(gym.make(args.task,cfg=cfg),
                                         clip_actions=agent.clip_actions)
            env = wrapped.unwrapped
            added_yaw=env.reward_manager.get_term_cfg('normalized_body_yaw')
            original_yaw=env.reward_manager.get_term_cfg('yaw_error')
            assert added_yaw.weight==args.uniform_yaw_weight
            assert original_yaw.weight==-5. and original_yaw.func.__name__=='support_yaw_error'
            assert (original_yaw.params['tolerance'],original_yaw.params['extra_fraction'],
                    original_yaw.params['lead_steps'])==(.06,.1,1)
            robot = env.scene['robot']
            original_write, original_update = robot.write_data_to_sim, env.scene.update
            original_reward = env.reward_manager.compute
            try:
                runner = OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
                runner.load(str(args.checkpoint))
                if args.task=='DoubleFeet-ParentAnchoredRealForceWalk-v17':
                    from tools.parent_anchor_checks import verify_parent_anchor

                    report['parent_anchor_before'] = verify_parent_anchor(
                        runner.alg.save()['parent_anchor_audit'],checkpoint,0)
                validate_fixed_runner_lr(runner.alg)
                for key, value in (('optimizer_state_dict',runner.alg.optimizer.state_dict()),
                    ('actor_state_dict',runner.alg._raw_actor.state_dict()),
                    ('critic_state_dict',runner.alg._raw_critic.state_dict())):
                    assert_exact_tree(checkpoint[key],value)
                torch.save(dict(optimizer_state_dict=runner.alg.optimizer.state_dict(),
                    actor_state_dict=runner.alg._raw_actor.state_dict(),
                    critic_state_dict=runner.alg._raw_critic.state_dict()),
                    args.output.with_name('loaded_before.pt'))
                policy = runner.get_inference_policy(device=env.device)
                obs,_ = wrapped.reset()
                assert obs['policy'].shape == (512,270) and obs['critic'].shape == (512,47)
                report['initial_state_audit'] = snapshot_feedback_initial(env,obs)
                report['exploration03_audit'] = audit_native_exploration03(
                    runner.alg._raw_actor,agent.actor.distribution_cfg,policy(obs))
                registered = {mode:list(names)
                              for mode,names in env.event_manager.active_terms.items()}
                assert 'real_force' in registered['interval']
                assert all('push_robot' not in names for names in registered.values())
                report['registered_event_terms'] = registered
                controller = env._real_force_controller
                assert controller is env.event_manager.get_term_cfg('real_force').func.controller
                mixture = env.event_manager.get_term_cfg('payload_distribution').func
                targets = [mixture.specs[i]['bodies_after']
                           for i in mixture.case_index.cpu().tolist()]
                metadata = mixture.specs[2]
                report.update(case_index=mixture.case_index.cpu().tolist(),
                    stratum_key=mixture.stratum_key.cpu().tolist(),
                    case_names=list(mixture.case_names),
                    nominal=env._robust_nominal_cohort.cpu().tolist(),
                    staged_model_change_flags=[str(v)
                        for v in env.sim.physics_manager._model_changes],
                    property_sampling_scope='Pre-step audit retains staged public/solver views. '
                        'Newton notifies the solver of inertial changes before first integration. '
                        'Strict three-backend snapshots are after physics tick1,'
                        'policy tick25,and12s; '
                        'no extra step,forced flush,settling period or discarded startup sample.')
                base = robot.body_names.index('base_link')
                other = [i for i in range(len(robot.body_names)) if i != base]
                start = env._sim_step_counter
                last_write = last_update = start
                report['start_counter'] = start
                reward_index = env.reward_manager.active_terms.index('normalized_body_yaw')
                motor = robot.actuators['motors']

                def write():
                    nonlocal last_write
                    value = original_write()
                    counter = env._sim_step_counter
                    if counter != last_write:
                        assert counter == last_write+1
                        last_write = counter
                        bound = wp.to_torch(robot.data._sim_bind_body_external_wrench)
                        arrays['clock'].append(counter)
                        arrays['requested_force'].append(controller.pulse.last_force.cpu().numpy().copy())
                        arrays['remaining'].append(controller.pulse.remaining.cpu().numpy().copy())
                        arrays['bound_force'].append(bound[:,base,:3].cpu().numpy().copy())
                        arrays['other_force_max'].append(bound[:,other,:3].abs().amax((1,2)).cpu().numpy().copy())
                        arrays['torque_max'].append(bound[:,:,3:].abs().amax((1,2)).cpu().numpy().copy())
                    return value

                def update(dt):
                    nonlocal last_update
                    value = original_update(dt)
                    counter = env._sim_step_counter
                    if counter != last_update:
                        assert counter == last_update+1
                        last_update = counter
                        bound = wp.to_torch(robot.data._sim_bind_body_external_wrench)
                        arrays['post_wrench_max'].append(bound.abs().amax((1,2)).cpu().numpy().copy())
                        if counter == start+1:
                            report['first_tick_properties'] = read_batched_properties(
                                env,metadata,properties_by_world=targets)
                    return value

                def reward(dt):
                    error = (robot.data.root_link_ang_vel_b.torch[:,2]
                             - env.command_manager.get_command('base_velocity')[:,2])
                    arrays['yaw_error'].append(error.cpu().numpy().copy())
                    value = original_reward(dt)
                    arrays['yaw_weighted_cost'].append(env.reward_manager._step_reward[:,reward_index].cpu().numpy().copy())
                    for key, current in (('motor_effort',motor.applied_effort),
                        ('motor_effort_limit',motor.motor_effort_limit),
                        ('joint_velocity',robot.data.joint_vel.torch)):
                        arrays[key].append(current.cpu().numpy().copy())
                    return value

                robot.write_data_to_sim, env.scene.update = write, update
                env.reward_manager.compute = reward
                with torch.inference_mode():
                    for step in range(600):
                        obs,rewards,done,_ = wrapped.step(policy(obs))
                        assert torch.isfinite(obs['policy']).all() and torch.isfinite(rewards).all()
                        if step == 24:
                            report['early_properties'] = read_batched_properties(
                                env,metadata,properties_by_world=targets)
                            data = env.sim.physics_manager._solver.mjw_data
                            count = int(data.nacon.numpy()[0])
                            report['contact_friction'] = (
                                data.contact.friction.numpy()[:count].tolist())
                            report['contact_world_ids'] = (
                                data.contact.worldid.numpy()[:count].tolist())
                for key, value in (('optimizer_state_dict',runner.alg.optimizer.state_dict()),
                    ('actor_state_dict',runner.alg._raw_actor.state_dict()),
                    ('critic_state_dict',runner.alg._raw_critic.state_dict())):
                    assert_exact_tree(checkpoint[key],value)
                torch.save(dict(optimizer_state_dict=runner.alg.optimizer.state_dict(),
                    actor_state_dict=runner.alg._raw_actor.state_dict(),
                    critic_state_dict=runner.alg._raw_critic.state_dict()),
                    args.output.with_name('loaded_after.pt'))
                assert last_write-start == last_update-start == 6000
                if args.task=='DoubleFeet-ParentAnchoredRealForceWalk-v17':
                    report['parent_anchor_after'] = verify_parent_anchor(
                        runner.alg.save()['parent_anchor_audit'],checkpoint,0)
                    assert report['parent_anchor_before']==report['parent_anchor_after']
                report.update(final_properties=read_batched_properties(env,metadata,properties_by_world=targets),
                    sampled_mu=env.event_manager.get_term_cfg('physics_material').func.sampled_mu.cpu().tolist(),
                    no_optimizer_update=True, all_original_weights_and_optimizer_states_exact=True,
                    physics_ticks=6000, events=controller.events, resets=controller.resets,
                    status='measured_pending_cleanup')
            finally:
                robot.write_data_to_sim, env.scene.update = original_write, original_update
                env.reward_manager.compute = original_reward
                wrapped.close()
            receipts = list(receipt_directory.glob('*.json'))
            assert len(receipts) == 1 and controller.closed and not controller.hook.installed
            report['force_receipt'] = json.loads(receipts[0].read_text())
            report['force_receipt_sha256'] = sha(receipts[0])
            assert report['force_receipt']['callback_cleanup_restored']
        report.update(status='completed',accepted_preflight=True)
    except Exception as exc:
        report.update(status='error',accepted_preflight=False,error=repr(exc))
        raise
    finally:
        with trace.open('xb') as stream:
            np.savez_compressed(stream,**{key:np.asarray(value) for key,value in arrays.items()})
        report['raw_trace'] = dict(path=str(trace),sha256=sha(trace))
        with args.output.open('x') as stream:
            json.dump(report,stream,indent=2,allow_nan=False)
            stream.write('\n')
        print(json.dumps(dict(status=report['status'],accepted_preflight=report['accepted_preflight'],
            physics_ticks=report.get('physics_ticks'),events=len(report.get('events',[])),
            error=report.get('error'))),flush=True)


if __name__ == '__main__':
    main()
