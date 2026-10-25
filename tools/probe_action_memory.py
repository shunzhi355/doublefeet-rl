"""Native causal-history, host packing, actor equivalence and symmetry checks; no training."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--trained-policy",
        action="store_true",
        help="Check causal packing for trained270input policy, without zero-column equivalence",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fresh output required")

    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from tensordict import TensorDict

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.action_memory import ActionMemoryHistory, augment_memory_mirror
    from doublefeet_rl.command_scaling import mlp_output
    from doublefeet_rl.observations import TERM_DIMS
    from tools.train_payload import sha

    assert sha(args.checkpoint) == args.checkpoint_sha256
    task = "DoubleFeet-MemoryBarrierWalk-v5"
    cfg, _ = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=newton_mjwarp",
            "env.commands.base_velocity.ranges.lin_vel_x=[0.06,0.06]",
            "env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]",
            "env.commands.gait.frequency_hz=[1.0,1.0]",
        ],
    )
    cfg.scene.num_envs = 8
    cfg.nominal_fraction = 0.25
    cfg.seed = 3292
    cfg.observations.policy.enable_corruption = False
    cfg.validate()
    state = torch.load(args.checkpoint, map_location="cuda", weights_only=False)["actor_state_dict"]
    assert state["mlp.0.weight"].shape == (128, 270)
    if not args.trained_policy:
        assert not state["mlp.0.weight"][:, 220:].any()
    old_state = dict(state)
    old_state["mlp.0.weight"] = state["mlp.0.weight"][:, :220].contiguous()
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            names = list(env.observation_manager.active_terms["policy"])
            assert names[-1] == "requested_actions" and len(names) == 9, names
            host = ActionMemoryHistory(8, env.device)
            previous = torch.zeros(8, 10, device=env.device)
            maximum_error = 0.0
            for step in range(51):
                if step == 26:
                    obs, _ = wrapped.reset()
                    host.reset()
                    previous.zero_()
                assert obs["policy"].shape == (8, 270) and obs["critic"].shape == (8, 47)
                torch.testing.assert_close(obs["policy"][:, -10:], previous.clamp(-1, 1))
                frame = torch.cat(
                    [
                        part.reshape(8, 5, dim)[:, -1]
                        for part, dim in zip(
                            obs["policy"][:, :220].split([5 * d for d in TERM_DIMS], dim=-1),
                            TERM_DIMS,
                            strict=True,
                        )
                    ],
                    -1,
                )
                torch.testing.assert_close(host.append(frame, previous), obs["policy"])
                action = mlp_output(state, obs["policy"])
                if not args.trained_policy:
                    old_action = mlp_output(old_state, obs["policy"][:, :220])
                    error = float((old_action - action).abs().max())
                    maximum_error = max(maximum_error, error)
                    torch.testing.assert_close(old_action, action, atol=1e-5, rtol=1e-5)
                # Native environment returns dict; RSL wrapper supplies TensorDict.
                mirrored, mirrored_actions = augment_memory_mirror(
                    None, TensorDict(obs, batch_size=[8]), action
                )
                assert mirrored["policy"].shape == (16, 270)
                assert mirrored["critic"].shape == (16, 47) and mirrored_actions.shape == (16, 10)
                previous = action.detach()
                obs, _, terminated, truncated, _ = wrapped.step(previous)
                assert not terminated.any() and not truncated.any(), (
                    "Unexpected reset invalidates probe"
                )
            report = {
                "accepted_preflight": True,
                "task": task,
                "checkpoint_sha256": args.checkpoint_sha256,
                "native_actor_dim": 270,
                "native_critic_dim": 47,
                "native_policy_terms": names,
                "checked_frames": 51,
                "reset_warm_start_checked": True,
                "host_packing_matches_native": True,
                "previous_issued_request_verified": True,
                "zero_column_equivalence_checked": not args.trained_policy,
                "zero_column_actor_max_error": None if args.trained_policy else maximum_error,
                "tensor_dict_symmetry_checked": True,
                "not_behavioral_qualification": True,
                "hardware_qualified": False,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
