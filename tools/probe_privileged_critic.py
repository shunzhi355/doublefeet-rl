"""Native208 load/state/read-only preflight,512 worlds x200 ticks, no learning."""

import argparse
import hashlib
import importlib.metadata
import json
from functools import partial
from pathlib import Path


def numpy_domain(raw):
    import numpy as np

    inertia = raw['inertia']
    compact = np.stack([inertia[:, i, j] for i, j in
                        ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], -1)/.005
    return np.concatenate((compact, raw['mass'][:, None]/1.3-1,
        (raw['mu'][:, None]-.8)/.3, raw['stiffness']/8-1, raw['damping']/.15-1,
        raw['motor_effort_limit']/1.6671305-1, raw['motor_velocity_limit']/5.235987756-1,
        raw['action_delay'][:, None], raw['measurement_delays']), -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-checkpoint', type=Path, required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--override', action='append', default=[])
    parser.add_argument('--long-history', action='store_true')
    parser.add_argument('--actor-variance-seed', action='store_true')
    args = parser.parse_args()
    if args.actor_variance_seed and not args.long_history:
        parser.error('Actor variance seeding requires the explicit long-history contract')
    npz = args.output.with_suffix('.npz')
    if args.output.exists() or npz.exists():
        parser.error('Fresh JSON and NPZ destinations required')

    import gymnasium as gym
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.privileged_critic import (
        augment_privileged_mirror,
        contact_raw,
        domain_raw,
    )
    from tools.cycle_critic_checkpoint import expand_privileged_checkpoint
    from tools.exploration_checks import audit_native_exploration03
    from tools.learning_rate_checks import assert_exact_tree, validate_fixed_runner_lr
    from tools.train_payload import sha

    expand = expand_privileged_checkpoint
    mirror = augment_privileged_mirror
    actor_dimension = 270
    if args.long_history:
        from doublefeet_rl.command_scaling import mlp_output
        from doublefeet_rl.long_history import (
            LongActionMemoryHistory,
            augment_long_mirror,
            latest_frame_and_request,
            short_history_view,
        )
        from tools.long_history_checkpoint import expand_long_history_checkpoint

        expand = partial(expand_long_history_checkpoint,
                         actor_variance_seed=args.actor_variance_seed)
        mirror, actor_dimension = augment_long_mirror, 2700
    torch.set_num_threads(1)
    assert sha(args.source_checkpoint) == args.source_sha256
    assert sha(args.checkpoint) == args.checkpoint_sha256
    source = torch.load(args.source_checkpoint, map_location='cpu', weights_only=False)
    expanded = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert_exact_tree(expand(source), expanded)
    task = ('DoubleFeet-LongMemoryPrivilegedWalk-v15' if args.long_history
            else 'DoubleFeet-PrivilegedMemoryWalk-v14')
    cfg, agent = resolve_task_config(task, 'rsl_rl_cfg_entry_point',
                                    overrides=['physics=newton_mjwarp', *args.override])
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    cfg.scene.num_envs, cfg.seed = 512, 3295
    assert cfg.rewards.cycle_lateral_drift.weight == -1.
    assert agent.num_steps_per_env == 48 and agent.algorithm.learning_rate == 1.5e-5
    cfg.validate()
    with launch_simulation(cfg, {'visualizer': None, 'visualizer_explicit': True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        env = wrapped.unwrapped
        original_compute = env.reward_manager.compute
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(str(args.checkpoint))
            validate_fixed_runner_lr(runner.alg)
            assert_exact_tree(expanded['optimizer_state_dict'], runner.alg.optimizer.state_dict())
            assert_exact_tree(expanded['actor_state_dict'], runner.alg._raw_actor.state_dict())
            assert_exact_tree(expanded['critic_state_dict'], runner.alg._raw_critic.state_dict())
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            assert obs['policy'].shape == (512, actor_dimension)
            assert obs['critic'].shape == (512, 208)
            assert not obs['critic'][:, 47:150].any()
            exploration = audit_native_exploration03(
                runner.alg._raw_actor, agent.actor.distribution_cfg, policy(obs))
            static = {k: v.cpu().numpy().copy() for k, v in domain_raw(env).items()}
            expected_domain = numpy_domain({k: v.astype(np.float64) for k, v in static.items()})
            np.testing.assert_allclose(obs['critic'][:, 150:203].cpu(), expected_domain,
                                       rtol=0, atol=5e-7)
            term = env.reward_manager.get_term_cfg('cycle_lateral_drift').func
            support_cfg = env.reward_manager.get_term_cfg('support').params['sensor_cfg']
            sensor = env.scene.sensors[support_cfg.name]
            arrays = {name: [] for name in ('critic', 'policy_requests', 'request',
                'height', 'minimum_clearance', 'foot_force', 'error', 'mean', 'cost', 'moving')}
            errors, means, costs, moving_rows = [], [], [], []
            maximum_parent_output_error = 0.
            if args.long_history:
                host = LongActionMemoryHistory(512, device=env.device)
                shadow = {k: v.to(env.device) for k, v in source['actor_state_dict'].items()}
                arrays.update(actor_frame=[], actor_request=[], actor_sha256=[])

                def record_actor(observation):
                    frame, previous = latest_frame_and_request(observation['policy'])
                    assert torch.equal(host.append(frame, previous), observation['policy'])
                    arrays['actor_frame'].append(frame.cpu().numpy().copy())
                    arrays['actor_request'].append(previous.cpu().numpy().copy())
                    raw = observation['policy'].cpu().numpy().tobytes(order='C')
                    arrays['actor_sha256'].append(hashlib.sha256(raw).hexdigest().encode('ascii'))

                record_actor(obs)

            def reward_compute(dt):
                error = (env.scene['robot'].data.root_link_lin_vel_b.torch[:, 1]
                         - env.command_manager.get_command('base_velocity')[:, 1])
                errors.append(error.cpu().numpy().copy())
                moving_rows.append(env.command_manager.get_term('gait').moving.cpu().numpy().copy())
                reward = original_compute(dt)
                means.append(term.window.mean.cpu().numpy().copy())
                costs.append(term.cost.cpu().numpy().copy())
                return reward

            env.reward_manager.compute = reward_compute
            request_history = np.zeros((512, 5, 10), dtype=np.float64)
            maxima = dict(cycle=0., request=0., summary=0., domain=0., contact=0.)
            with torch.inference_mode():
                for tick in range(1, 201):
                    control = policy(obs)
                    if args.long_history:
                        original = mlp_output(shadow, short_history_view(obs['policy']))
                        torch.testing.assert_close(control, original, atol=1e-5, rtol=1e-5)
                        maximum_parent_output_error = max(maximum_parent_output_error,
                            float((control-original).abs().max()))
                    obs, reward, done, _ = wrapped.step(control)
                    assert not done.any() and torch.isfinite(reward).all()
                    if args.long_history:
                        record_actor(obs)
                    actual = obs['critic'].cpu().numpy().copy()
                    request = env.action_manager.action.clamp(-1, 1).cpu().numpy().copy()
                    request_history[:, :-1] = request_history[:, 1:].copy()
                    request_history[:, -1] = request
                    recent = np.stack(errors[-50:]).astype(np.float64)
                    mean = recent.sum(0)/50
                    expected_cost = np.minimum((mean/.003)**2, 25)*moving_rows[-1]*(tick >= 50)
                    np.testing.assert_allclose(means[-1], mean, rtol=0, atol=1e-7)
                    np.testing.assert_allclose(costs[-1], expected_cost, rtol=0, atol=3e-5)
                    cycle = np.zeros((512, 51))
                    cycle[:, 50-len(recent):50] = recent.T
                    cycle[:, 50] = min(tick, 50)/50
                    raw_contact = {k: v.cpu().numpy().copy() for k, v in contact_raw(env).items()}
                    expected_contact = np.concatenate((
                        (raw_contact['height'][:, None].astype(np.float64)-.18127281)/.01,
                        raw_contact['minimum_clearance'].astype(np.float64)/.01,
                        raw_contact['foot_force'].astype(np.float64)/20), -1)
                    summary = np.stack((means[-1].astype(np.float64)/.003,
                                        costs[-1].astype(np.float64)/25), -1)
                    parts = dict(cycle=(actual[:, 47:98], cycle, 1e-7),
                        request=(actual[:, 98:148], request_history.reshape(512, 50), 0.),
                        summary=(actual[:, 148:150], summary, 2e-6),
                        domain=(actual[:, 150:203], expected_domain, 5e-7),
                        contact=(actual[:, 203:208], expected_contact, 2e-6))
                    for key, (value, expected, tolerance) in parts.items():
                        np.testing.assert_allclose(value, expected, rtol=0, atol=tolerance)
                        maxima[key] = max(maxima[key], float(np.abs(value-expected).max()))
                    assert torch.equal(obs['critic'][:, 98:148], obs['policy'][:, -50:])
                    protected = [obs['policy'], term.window.history, term.window.mean,
                        term.window.count, term.cost, env.action_manager.action,
                        wp.to_torch(sensor._data._net_normal_forces_w_history),
                        wp.to_torch(sensor._timestamp_last_update)]
                    before = [v.clone() for v in protected]
                    cpu, cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
                    repeated = env.observation_manager.compute_group('critic', update_history=False)
                    assert torch.equal(repeated, obs['critic'])
                    assert all(torch.equal(a, b) for a, b in zip(protected, before, strict=True))
                    assert torch.equal(cpu, torch.get_rng_state())
                    assert torch.equal(cuda, torch.cuda.get_rng_state())
                    mirrored, _ = mirror(None, obs=obs)
                    assert mirrored['critic'].shape == (1024, 208)
                    assert mirrored['policy'].shape == (1024, actor_dimension)
                    arrays['critic'].append(actual)
                    arrays['policy_requests'].append(obs['policy'][:, -50:].cpu().numpy().copy())
                    arrays['request'].append(request)
                    for key in ('height', 'minimum_clearance', 'foot_force'):
                        arrays[key].append(raw_contact[key])
                    for key, values in (('error', errors), ('mean', means),
                                        ('cost', costs), ('moving', moving_rows)):
                        arrays[key].append(values[-1])
            assert_exact_tree(expanded['optimizer_state_dict'], runner.alg.optimizer.state_dict())
            assert_exact_tree(expanded['actor_state_dict'], runner.alg._raw_actor.state_dict())
            for key, value in domain_raw(env).items():
                np.testing.assert_array_equal(value.cpu().numpy(), static[key])
            with npz.open('xb') as stream:
                np.savez_compressed(stream, **{k: np.stack(v) for k, v in arrays.items()},
                                    **{'domain_'+k: v for k, v in static.items()})
            result = dict(accepted_preflight=True, task=task, actor_dimension=actor_dimension,
                critic_dimension=208, source_sha256=args.source_sha256,
                checkpoint_sha256=args.checkpoint_sha256, actor_parameters_exact=True,
                native_adam_moments_steps_and_lr_preserved=True, no_optimizer_update=True,
                num_envs=512, policy_ticks=200, exploration03_audit=exploration,
                all512x200_privileged_inputs_recomputed=True,
                actual_policy_and_critic_request_histories_equal=True,
                repeated_critic_observations_force_history_and_rng_read_only=True,
                maxima=maxima, critic_state_trace=dict(path=str(npz), sha256=sha(npz)),
                accepted=False, hardware_qualified=False)
            if args.long_history:
                result.update(history_samples=50, actor_history_hash_samples=201,
                    actor_variance_seed=args.actor_variance_seed,
                    all201x512x2700_host_packing_bitwise_equal=True,
                    same_observation_parent270_output_maximum_float32_error=maximum_parent_output_error,
                    actor_trace_scope='Reset plus200 ticks: raw latest44 states/10 requests and '
                        'SHA256 of every actual512x2700 history tensor. Rebuild all nine buffers '
                        'independently before PPO; no future samples or simulator domain labels.')
            with args.output.open('x') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write('\n')
            print(json.dumps(result), flush=True)
        finally:
            env.reward_manager.compute = original_compute
            wrapped.close()


if __name__ == '__main__':
    main()
