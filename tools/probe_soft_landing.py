"""Fixed100-tick native soft-landing formula probe; no learning or qualification."""

import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fresh output required")

    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.landing import soft_landing_cost
    from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height
    from doublefeet_rl.tasks.mdp.soft_landing_reward import corner_state
    from tools.soft_landing_checks import audit_native_soft_landing
    from tools.train_payload import sha

    assert sha(args.checkpoint) == args.checkpoint_sha256
    task = "DoubleFeet-SoftLandingMemoryWalk-v10"
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *args.override]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = 512, 3294
    cfg.observations.policy.enable_corruption = True
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            env = wrapped.unwrapped
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=env.device)
            runner.load(str(args.checkpoint))
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 47)
            checks = [audit_native_soft_landing(env)]
            term = env.reward_manager.get_term_cfg("soft_landing")
            gait = env.command_manager.get_term("gait")
            rows = []
            with torch.inference_mode():
                for tick in range(100):
                    obs, reward, done, _ = wrapped.step(policy(obs))
                    assert not done.any() and torch.isfinite(reward).all()
                    assert torch.isfinite(obs["policy"]).all()
                    h, v = corner_state(env, **term.params)
                    expected = soft_landing_cost(h, v, gait.moving)
                    actual = term.func(env, **term.params)
                    assert torch.equal(actual, expected) and torch.isfinite(actual).all()
                    minimum = sole_minimum_height(env, **term.params)
                    # Geometry rounding check only, not an acceptance tolerance change.
                    torch.testing.assert_close(h.min(-1).values, minimum, atol=1e-7, rtol=0)
                    rows.append(
                        dict(
                            tick=tick,
                            time_s=(tick + 1) * env.step_dt,
                            cost_mean=float(actual.mean()),
                            cost_max=float(actual.max()),
                            positive_cost_envs=int((actual > 0).sum()),
                            corner_height_min=float(h.min()),
                            corner_downward_speed_max=float((-v).clamp_min(0).max()),
                        )
                    )
                    if tick in (49, 99):
                        checks.append(audit_native_soft_landing(env))
            assert any(r["positive_cost_envs"] for r in rows[50:])
            assert sha(args.checkpoint) == args.checkpoint_sha256
            report = dict(
                accepted_preflight=True,
                checkpoint_sha256=args.checkpoint_sha256,
                task=task,
                seed=3294,
                num_envs=512,
                policy_ticks=100,
                policy_dt_s=env.step_dt,
                observations_corruption=True,
                no_optimizer_update=True,
                native_formula_all512x100_exact=True,
                minimum_corner_geometry_matches_existing=True,
                read_only_audits=checks,
                per_tick=rows,
                no_actor_input_or_action_modification=True,
                accepted=False,
                hardware_qualified=False,
                scope="Two seconds including startup. Post-step formula/geometry check, "
                "not500Hz impact, hardware loading or delivery qualification.",
            )
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
