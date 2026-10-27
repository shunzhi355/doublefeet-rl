"""Twelve declared native steps, one reset: verify v9 reward timing, not qualification."""

import argparse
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
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.command_scaling import mlp_output
    from doublefeet_rl.yaw_change import yaw_change_cost
    from tools.train_payload import sha
    from tools.yaw_change_checks import audit_native_yaw_change

    assert sha(args.checkpoint) == args.checkpoint_sha256
    task = "DoubleFeet-YawChangeMemoryWalk-v9"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                 overrides=["physics=newton_mjwarp", *args.override])
    cfg.scene.num_envs, cfg.seed = 512, 3294
    cfg.validate()
    state = torch.load(args.checkpoint, map_location="cuda", weights_only=False)["actor_state_dict"]
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            audit = audit_native_yaw_change(env)
            term = env.reward_manager.get_term_cfg("yaw_change")
            assert "yaw_change" in env.reward_manager.active_terms
            h = term.func.history
            nonzero, maximum = 0, 0.
            for step in range(12):
                if step == 6:
                    obs, _ = wrapped.reset()
                    assert not h.ready.any() and not h.cached.any() and (h.steps == -1).all()
                assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 47)
                previous, ready = h.previous.clone(), h.ready.clone()
                with torch.inference_mode():
                    action = mlp_output(state, obs["policy"])
                    obs, _, terminated, truncated, _ = wrapped.step(action)
                assert not terminated.any() and not truncated.any(), "Unexpected episode reset"
                yaw = env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2]
                expected = yaw_change_cost(yaw, previous) * ready
                assert torch.equal(h.cached, expected) and torch.equal(h.previous, yaw)
                assert h.ready.all() and torch.equal(h.steps, env.episode_length_buf)
                assert torch.equal(term.func(env), expected), "Repeated query changed cost"
                assert torch.isfinite(expected).all() and (expected <= 25).all()
                if step in (0, 6):
                    assert not expected.any()
                else:
                    nonzero += int((expected > 0).sum())
                maximum = max(maximum, float(expected.max()))
            assert nonzero > 0 and sha(args.checkpoint) == args.checkpoint_sha256
            report = dict(accepted_preflight=True, task=task,
                checkpoint_sha256=args.checkpoint_sha256,
                declared_native_steps=12, num_envs=512, explicit_resets=2,
                actor_dim=270, critic_dim=47, nonzero_env_step_costs=nonzero, max_cost=maximum,
                real_step_cost_exact=True, native_manager_reset_verified=True,
                first_post_reset_reward_zero=True, no_optimizer_update=True,
                wiring_audit=audit, not_behavioral_qualification=True, hardware_qualified=False)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
