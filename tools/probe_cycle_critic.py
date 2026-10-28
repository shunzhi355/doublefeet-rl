"""Native zero-embedding/load and200-tick reward-memory audit; never an optimizer update."""

import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    state_path = args.output.with_suffix(".npz")
    if args.output.exists() or state_path.exists():
        parser.error("Fresh output required")

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.cycle_critic import augment_cycle_mirror, critic_cycle_observation
    from tools.cycle_critic_checkpoint import expand_cycle_checkpoint
    from tools.exploration_checks import audit_native_exploration03
    from tools.learning_rate_checks import assert_exact_tree, validate_fixed_runner_lr
    from tools.train_payload import sha

    assert sha(args.source_checkpoint) == args.source_sha256
    assert sha(args.checkpoint) == args.checkpoint_sha256
    source = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    changed = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert_exact_tree(expand_cycle_checkpoint(source), changed)
    task = "DoubleFeet-CycleStateMemoryWalk-v13"
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *args.override]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = 512, 3295
    assert cfg.rewards.cycle_lateral_drift.weight == -.25
    assert agent.num_steps_per_env == 48 and agent.algorithm.learning_rate == 1.5e-5
    cfg.validate()
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        env = wrapped.unwrapped
        original_compute = env.reward_manager.compute
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(str(args.checkpoint))
            validate_fixed_runner_lr(runner.alg)
            assert_exact_tree(changed["optimizer_state_dict"], runner.alg.optimizer.state_dict())
            assert_exact_tree(source["actor_state_dict"], runner.alg._raw_actor.state_dict())
            assert_exact_tree(changed["critic_state_dict"], runner.alg._raw_critic.state_dict())
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 98)
            assert not obs["critic"][:, 47:].any()
            exploration = audit_native_exploration03(
                runner.alg._raw_actor, agent.actor.distribution_cfg, policy(obs)
            )
            term = env.reward_manager.get_term_cfg("cycle_lateral_drift")
            errors, rows, state_history = [], [], []
            max_mean = max_cost = max_state = 0.

            def compute(dt):
                nonlocal max_mean, max_cost
                command = env.command_manager.get_command("base_velocity")
                velocity = env.scene["robot"].data.root_link_lin_vel_b.torch
                error = (velocity[:, 1] - command[:, 1]).detach().cpu().numpy().copy()
                moving = env.command_manager.get_term("gait").moving.cpu().numpy().copy()
                errors.append(error)
                reward = original_compute(dt)
                mean = np.stack(errors[-50:]).astype(np.float64).sum(0) / 50
                expected = np.minimum((mean/.003)**2, 25) * moving * (len(errors) >= 50)
                actual_mean = term.func.window.mean.cpu().numpy().copy()
                actual_cost = term.func.cost.cpu().numpy().copy()
                np.testing.assert_allclose(actual_mean, mean, rtol=0, atol=1e-7)
                np.testing.assert_allclose(actual_cost, expected, rtol=0, atol=3e-5)
                max_mean = max(max_mean, float(np.abs(actual_mean-mean).max()))
                max_cost = max(max_cost, float(np.abs(actual_cost-expected).max()))
                protected = [term.func.window.history, term.func.window.count,
                             term.func.window.mean, term.func.cost, command, velocity]
                snapshots = [v.clone() for v in protected]
                cpu_rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state().clone()
                a, b = critic_cycle_observation(env), critic_cycle_observation(env)
                assert torch.equal(a, b)
                assert all(torch.equal(a, b) for a, b in zip(protected, snapshots, strict=True))
                assert torch.equal(cpu_rng, torch.get_rng_state())
                assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
                rows.append(dict(tick=len(errors), lateral_error_m_s=error.tolist(),
                    moving=moving.tolist(), mean_m_s=actual_mean.tolist(),
                    cost=actual_cost.tolist()))
                return reward

            env.reward_manager.compute = compute
            with torch.inference_mode():
                for _ in range(200):
                    obs, reward, done, _ = wrapped.step(policy(obs))
                    assert not done.any() and torch.isfinite(reward).all()
                    expected = np.zeros((512, 51), dtype=np.float32)
                    recent = np.stack(errors[-50:]).T
                    expected[:, 50-recent.shape[1]:50] = recent
                    expected[:, 50] = min(len(errors), 50)/50
                    actual = obs["critic"][:, 47:].cpu().numpy().copy()
                    state_history.append(actual)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
                    max_state = max(max_state, float(np.abs(actual-expected).max()))
                    assert torch.isfinite(obs["policy"]).all()
                    assert torch.isfinite(obs["critic"]).all()
                    mirrored, _ = augment_cycle_mirror(None, obs=obs)
                    assert mirrored["critic"].shape == (1024, 98)
                    assert torch.equal(mirrored["critic"][512:, 47:97], -obs["critic"][:, 47:97])
                    assert torch.equal(mirrored["critic"][512:, 97:], obs["critic"][:, 97:])
            assert_exact_tree(changed["optimizer_state_dict"], runner.alg.optimizer.state_dict())
            assert_exact_tree(source["actor_state_dict"], runner.alg._raw_actor.state_dict())
            assert sha(args.source_checkpoint) == args.source_sha256
            assert sha(args.checkpoint) == args.checkpoint_sha256
            with state_path.open("xb") as stream:
                np.savez_compressed(stream, critic_state=np.stack(state_history))
            report = dict(accepted_preflight=True, task=task, source_sha256=args.source_sha256,
                checkpoint_sha256=args.checkpoint_sha256, actor_dimension=270, critic_dimension=98,
                actor_parameters_exact=True, native_adam_moments_steps_and_lr_preserved=True,
                new_critic_columns_and_moments_initially_zero=True, no_optimizer_update=True,
                num_envs=512, policy_ticks=200, rollout_steps=48, window_samples=50,
                weight=-.25, tolerance_m_s=.003, cost_cap=25., exploration03_audit=exploration,
                all512x200_reward_windows_and_ordered_critic_states_recomputed=True,
                duplicate_observations_read_only_and_rng_unchanged=True,
                mirror_negates_only_error_history_preserves_fill=True,
                maximum_mean_error=max_mean, maximum_cost_error=max_cost,
                maximum_critic_state_error=max_state, per_tick=rows,
                critic_state_trace=dict(path=str(state_path), sha256=sha(state_path),
                                        shape=[200, 512, 51], dtype="float32"),
                accepted=False, hardware_qualified=False)
            with args.output.open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps({k: v for k, v in report.items() if k != "per_tick"}))
        finally:
            env.reward_manager.compute = original_compute
            wrapped.close()


if __name__ == "__main__":
    main()
