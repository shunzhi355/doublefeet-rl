"""Read-only native reward-versus-post-step gait-clock audit; no physics or reward changes."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Fresh diagnostic artifact required")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
    from doublefeet_rl.tasks.mdp.rewards import support_cost
    from tools.prepare_robustness import PAYLOAD_SHA
    from tools.train_payload import sha

    assert sha(args.checkpoint) == args.checkpoint_sha256 and sha(args.payload) == PAYLOAD_SHA
    task = "DoubleFeet-MemoryCommandWalk-v5"
    cfg, _ = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=newton_mjwarp",
            "env.commands.base_velocity.ranges.lin_vel_x=[0.06,0.06]",
            "env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]",
            "env.commands.gait.frequency_hz=[1.0,1.0]",
            "env.scene.robot.spawn.usd_path=" + str(args.payload.resolve()),
        ],
    )
    cfg.seed, cfg.scene.num_envs, cfg.episode_length_s = 3294, 8, 7.0
    cfg.observations.policy.enable_corruption = True
    captured = {}

    def record_unchanged_support(env, sensor_cfg):
        gait = env.command_manager.get_term("gait")
        value = support_cost(env, sensor_cfg)
        captured.update(
            phase=gait.phase.clone(),
            desired=gait.desired_contact.clone(),
            value=value.clone(),
            advance=env.step_dt * gait.command[:, 0] * gait.moving,
        )
        return value  # observational wrapper; no reward or state modification

    cfg.rewards.support.func = record_unchanged_support
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            state = torch.load(args.checkpoint, map_location=env.device, weights_only=False)[
                "actor_state_dict"
            ]
            _validate_mlp(state, 270, 10, True)
            obs, _ = wrapped.reset()
            delta, disagreement, phase_error, examples = [], [], [], []
            with torch.inference_mode():
                for step in range(300):
                    obs, reward, done, timeout, _ = wrapped.step(mlp_output(state, obs["policy"]))
                    assert not done.any() and not timeout.any(), (
                        "Do not compare clocks across resets"
                    )
                    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                    gait = env.command_manager.get_term("gait")
                    expected = (captured["phase"] + captured["advance"]) % 1
                    phase_error.append((gait.phase - expected).abs())
                    after = support_cost(
                        env, env.reward_manager.get_term_cfg("support").params["sensor_cfg"]
                    )
                    delta.append((after - captured["value"]).abs())
                    mask = (gait.desired_contact > 0.5) != (captured["desired"] > 0.5)
                    disagreement.append(mask.float())
                    if mask.any() and len(examples) < 8:
                        examples.append(
                            {
                                "step": step,
                                "reward_phase": captured["phase"].cpu().tolist(),
                                "post_step_phase": gait.phase.cpu().tolist(),
                                "reward_support_cost": captured["value"].cpu().tolist(),
                                "post_step_support_cost": after.cpu().tolist(),
                            }
                        )
            report = {
                "task": task,
                "seed": 3294,
                "frames_per_env": 300,
                "num_envs": 8,
                "checkpoint_sha256": args.checkpoint_sha256,
                "payload_sha256": PAYLOAD_SHA,
                "source_sha256": sha(__file__),
                "step_dt_s": env.step_dt,
                "post_step_matches_reward_phase_plus_one_step_max_error": float(
                    torch.stack(phase_error).max()
                ),
                "support_cost_absolute_difference_mean": float(torch.stack(delta).mean()),
                "support_cost_absolute_difference_max": float(torch.stack(delta).max()),
                "per_foot_contact_label_disagreement_fraction": float(
                    torch.stack(disagreement).mean()
                ),
                "examples": examples,
                "accepted": False,
                "hardware_qualified": False,
                "scope": "Native observational wrapper returns the original support reward "
                "unchanged. Compares the same physical post-step state with reward-time versus "
                "evaluator-time gait phase. No resets occur in this audit; no training, "
                "gate modification, or claim of a proven fix.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in report.items() if k != "examples"}))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
