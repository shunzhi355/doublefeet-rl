"""Fixed200-tick native reward audit, with independent CPU windows at reward-compute time."""

import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-weight", type=float, choices=(-.25, -1.), default=-.25)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fresh output required")

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.cycle_drift_reward import CycleLateralDrift
    from tools.train_payload import sha

    assert sha(args.checkpoint) == args.checkpoint_sha256
    task = "DoubleFeet-CycleDriftMemoryWalk-v12"
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *args.override]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = 512, 3295
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        env = wrapped.unwrapped
        original_compute = env.reward_manager.compute
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(str(args.checkpoint))
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 47)
            term = env.reward_manager.get_term_cfg("cycle_lateral_drift")
            assert isinstance(term.func, CycleLateralDrift) and term.weight == args.expected_weight
            assert not term.func.window.count.any()
            errors, rows = [], []
            maximum_mean_error = maximum_cost_error = 0.

            def compute(dt):
                nonlocal maximum_mean_error, maximum_cost_error
                command = env.command_manager.get_command("base_velocity")
                velocity = env.scene["robot"].data.root_link_lin_vel_b.torch
                error = (velocity[:, 1] - command[:, 1]).detach().cpu().numpy().copy()
                moving = env.command_manager.get_term("gait").moving.cpu().numpy().copy()
                errors.append(error)
                reward = original_compute(dt)
                mean = np.stack(errors[-50:]).astype(np.float64).sum(0) / 50
                expected = np.minimum((mean / .003)**2, 25) * moving * (len(errors) >= 50)
                actual_mean = term.func.window.mean.cpu().numpy().copy()
                actual_cost = term.func.cost.cpu().numpy().copy()
                np.testing.assert_allclose(actual_mean, mean, rtol=0, atol=1e-7)
                np.testing.assert_allclose(actual_cost, expected, rtol=0, atol=3e-5)
                maximum_mean_error = max(maximum_mean_error, float(np.abs(actual_mean-mean).max()))
                maximum_cost_error = max(
                    maximum_cost_error, float(np.abs(actual_cost-expected).max())
                )
                assert term.func.window.count.tolist() == [min(len(errors), 50)] * 512
                assert torch.isfinite(term.func.cost).all()
                window = term.func.window
                protected = [window.history, window.mean, window.count, term.func.cost,
                             velocity, command, env.episode_length_buf]
                snapshots = [value.clone() for value in protected]
                cpu_rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state().clone()
                index, step = window.index, window.step
                assert torch.equal(term.func(env), snapshots[3])
                assert all(torch.equal(a, b) for a, b in zip(protected, snapshots, strict=True))
                assert (index, step) == (window.index, window.step)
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
                    assert torch.isfinite(obs["policy"]).all()
            assert len(rows) == 200 and any(max(r["cost"]) > 0 for r in rows[49:])
            assert sha(args.checkpoint) == args.checkpoint_sha256
            report = dict(accepted_preflight=True, checkpoint_sha256=args.checkpoint_sha256,
                          task=task, seed=3295, num_envs=512, policy_ticks=200,
                          window_samples=50, policy_dt_s=env.step_dt, gait_frequency_hz=1.,
                          tolerance_m_s=.003, weight=args.expected_weight, cost_cap=25.,
                          all512x200_cpu_window_recomputations_passed=True,
                          duplicate_calls_read_only_and_rng_unchanged=True,
                          maximum_mean_roundtrip_error=maximum_mean_error,
                          maximum_cost_roundtrip_error=maximum_cost_error,
                          per_tick=rows, no_optimizer_update=True, no_new_actor_inputs=True,
                          original_gates_unchanged=True, accepted=False, hardware_qualified=False,
                          scope="Reward construction audit including all first49 warmup samples; "
                          "not qualification, real-world calibration or loading verification.")
            with args.output.open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps({k: v for k, v in report.items() if k != "per_tick"}))
        finally:
            env.reward_manager.compute = original_compute
            wrapped.close()


if __name__ == "__main__":
    main()
