"""Load both checkpoints through native RSL; verify actual LR and exact inference identity."""

import argparse
import copy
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
    parser.add_argument("--unchanged", action="store_true",
                        help="Verify an unchanged1.5e-5 continuation, not an LR derivation")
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
    from tools.learning_rate_checks import (
        NEW_LR,
        OLD_LR,
        assert_exact_tree,
        compare_lr_only,
        compare_unchanged_checkpoint,
        validate_fixed_runner_lr,
    )
    from tools.train_payload import sha

    assert sha(args.source_checkpoint) == args.source_sha256
    assert sha(args.checkpoint) == args.checkpoint_sha256
    original = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    changed = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    compare = compare_unchanged_checkpoint if args.unchanged else compare_lr_only
    comparison = compare(original, changed)
    if args.unchanged:
        assert args.source_sha256 == args.checkpoint_sha256
    cfg, agent = resolve_task_config(
        "DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *args.override],
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = 512, 3293
    assert agent.algorithm.learning_rate == NEW_LR and agent.algorithm.schedule == "fixed"
    cfg.validate()
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(
            gym.make("DoubleFeet-AlignedMemoryWalk-v6", cfg=cfg), clip_actions=agent.clip_actions
        )
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.source_checkpoint))
            old_optimizer = copy.deepcopy(runner.alg.optimizer.state_dict())
            expected_before = NEW_LR if args.unchanged else OLD_LR
            assert all(g["lr"] == expected_before for g in runner.alg.optimizer.param_groups)
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 47)
            cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
            with torch.inference_mode():
                before = runner.get_inference_policy(device=agent.device)(obs).clone()
                runner.load(str(args.checkpoint))
                validate_fixed_runner_lr(runner.alg)
                after = runner.get_inference_policy(device=agent.device)(obs).clone()
            assert torch.isfinite(after).all() and torch.equal(before, after)
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
            native = compare(
                {"optimizer_state_dict": old_optimizer},
                {"optimizer_state_dict": runner.alg.optimizer.state_dict()},
            )
            for key, model in (("actor_state_dict", runner.alg._raw_actor),
                               ("critic_state_dict", runner.alg._raw_critic)):
                assert_exact_tree(original[key], model.state_dict())
            assert sha(args.source_checkpoint) == args.source_sha256
            assert sha(args.checkpoint) == args.checkpoint_sha256
            report = {
                "accepted_preflight": True, "source_sha256": args.source_sha256,
                "unchanged_checkpoint": args.unchanged,
                "checkpoint_sha256": args.checkpoint_sha256, "checkpoint_comparison": comparison,
                "native_optimizer_comparison": native,
                "configured_lr": runner.alg.learning_rate,
                "loaded_group_lrs": [g["lr"] for g in runner.alg.optimizer.param_groups],
                "schedule": runner.alg.schedule, "actor_shape": [512, 270],
                "critic_shape": [512, 47], "same_observation_actor_outputs_exact": True,
                "native_actor_and_critic_weights_exact": True,
                "load_and_inference_rng_unchanged": True,
                "no_environment_step_or_optimizer_update": True,
                "hardware_qualified": False,
            }
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
