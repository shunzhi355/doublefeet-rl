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
    parser.add_argument(
        "--task",
        default="DoubleFeet-AlignedMemoryWalk-v6",
        choices=(
            "DoubleFeet-AlignedMemoryWalk-v6",
            "DoubleFeet-SupportYawMemoryWalk-v7",
            "DoubleFeet-SupportYaw15MemoryWalk-v8",
            "DoubleFeet-YawChangeMemoryWalk-v9",
            "DoubleFeet-SoftLandingMemoryWalk-v10",
            "DoubleFeet-InertiaMixtureMemoryWalk-v11",
            "DoubleFeet-CycleDriftMemoryWalk-v12",
        ),
    )
    parser.add_argument(
        "--unchanged",
        action="store_true",
        help="Verify an unchanged1.5e-5 continuation, not an LR derivation",
    )
    parser.add_argument(
        "--audit-exploration03",
        action="store_true",
        help="Opt-in native fixed0.03 sampling audit; checkpoint stays unchanged",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fresh output required")
    if args.audit_exploration03 and (
        not args.unchanged
        or args.task
        not in (
            "DoubleFeet-SupportYawMemoryWalk-v7",
            "DoubleFeet-SoftLandingMemoryWalk-v10",
            "DoubleFeet-InertiaMixtureMemoryWalk-v11",
            "DoubleFeet-CycleDriftMemoryWalk-v12",
        )
    ):
        parser.error("Exploration03 audit requires unchanged v7/v10 research continuation")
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
        args.task,
        "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *args.override],
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = 512, 3293
    assert agent.algorithm.learning_rate == NEW_LR and agent.algorithm.schedule == "fixed"
    cfg.validate()
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.source_checkpoint))
            old_optimizer = copy.deepcopy(runner.alg.optimizer.state_dict())
            expected_before = NEW_LR if args.unchanged else OLD_LR
            assert all(g["lr"] == expected_before for g in runner.alg.optimizer.param_groups)
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (512, 270) and obs["critic"].shape == (512, 47)
            cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
            support_yaw_audit = None
            yaw_change_audit = None
            soft_landing_audit = None
            if args.task in (
                "DoubleFeet-SupportYawMemoryWalk-v7",
                "DoubleFeet-SupportYaw15MemoryWalk-v8",
                "DoubleFeet-YawChangeMemoryWalk-v9",
                "DoubleFeet-SoftLandingMemoryWalk-v10",
                "DoubleFeet-InertiaMixtureMemoryWalk-v11",
                "DoubleFeet-CycleDriftMemoryWalk-v12",
            ):
                from doublefeet_rl.gait_math import yaw_tracking_cost
                from doublefeet_rl.reward_timing import forecast_gait
                from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

                fixed15 = args.task == "DoubleFeet-SupportYaw15MemoryWalk-v8"
                if fixed15:
                    from doublefeet_rl.tasks.mdp.support_yaw15_reward import support_yaw15_error
                expected_func = support_yaw15_error if fixed15 else support_yaw_error
                extra_fraction = 0.15 if fixed15 else 0.1
                env = wrapped.unwrapped
                term = env.reward_manager.get_term_cfg("yaw_error")
                assert term.func is expected_func and term.weight == -5.0
                if fixed15:
                    assert "extra_fraction" not in term.params
                else:
                    assert term.params["extra_fraction"] == 0.1
                assert term.params["lead_steps"] == 1
                assert term.params["tolerance"] == 0.06
                gait = env.command_manager.get_term("gait")
                sensor = term.params["sensor_cfg"]
                force = env.scene.sensors[sensor.name].data.net_normal_forces_w.torch
                velocity = env.scene["robot"].data.root_link_ang_vel_b.torch
                command = env.command_manager.get_command("base_velocity")
                protected = (
                    force,
                    velocity,
                    command,
                    gait.phase,
                    gait.command,
                    env.episode_length_buf,
                )
                snapshots = [v.clone() for v in protected]
                _, desired = forecast_gait(gait.phase, gait.command, gait.moving, env.step_dt, 1)
                loaded = 1 - torch.exp(-(force[:, sensor.body_ids].norm(dim=-1) / 0.5).square())
                gate = torch.maximum(loaded.prod(-1), desired.clamp(0, 1).prod(-1))
                base_cost = yaw_tracking_cost(velocity[:, 2] - command[:, 2], 0.06)
                value = term.func(env, **term.params)
                assert torch.equal(value, base_cost * (1 + extra_fraction * gate))
                assert torch.isfinite(value).all()
                assert (value >= base_cost).all()
                assert (value <= base_cost * (1 + extra_fraction)).all()
                assert all(torch.equal(a, b) for a, b in zip(protected, snapshots, strict=True))
                clearance_weight = env.reward_manager.get_term_cfg("core_clearance").weight
                assert clearance_weight == cfg.rewards.core_clearance.weight
                support_yaw_audit = dict(
                    native_term_and_formula_verified=True,
                    extra_fraction=extra_fraction,
                    lead_steps=1,
                    input_state_unchanged=True,
                    gate_min=float(gate.min()),
                    gate_max=float(gate.max()),
                    adds_actor_inputs=False,
                    changes_acceptance_gates=False,
                    native_core_clearance_weight=clearance_weight,
                )
            if args.task == "DoubleFeet-YawChangeMemoryWalk-v9":
                from tools.yaw_change_checks import audit_native_yaw_change

                yaw_change_audit = audit_native_yaw_change(wrapped.unwrapped)
            if args.task == "DoubleFeet-SoftLandingMemoryWalk-v10":
                from tools.soft_landing_checks import audit_native_soft_landing

                soft_landing_audit = audit_native_soft_landing(wrapped.unwrapped)
            with torch.inference_mode():
                before = runner.get_inference_policy(device=agent.device)(obs).clone()
                runner.load(str(args.checkpoint))
                validate_fixed_runner_lr(runner.alg)
                after = runner.get_inference_policy(device=agent.device)(obs).clone()
                exploration03_audit = None
                if args.audit_exploration03:
                    from tools.exploration_checks import audit_native_exploration03

                    exploration03_audit = audit_native_exploration03(
                        runner.alg._raw_actor, agent.actor.distribution_cfg, after
                    )
            assert torch.isfinite(after).all() and torch.equal(before, after)
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
            native = compare(
                {"optimizer_state_dict": old_optimizer},
                {"optimizer_state_dict": runner.alg.optimizer.state_dict()},
            )
            for key, model in (
                ("actor_state_dict", runner.alg._raw_actor),
                ("critic_state_dict", runner.alg._raw_critic),
            ):
                assert_exact_tree(original[key], model.state_dict())
            assert sha(args.source_checkpoint) == args.source_sha256
            assert sha(args.checkpoint) == args.checkpoint_sha256
            report = {
                "accepted_preflight": True,
                "source_sha256": args.source_sha256,
                "unchanged_checkpoint": args.unchanged,
                "checkpoint_sha256": args.checkpoint_sha256,
                "checkpoint_comparison": comparison,
                "native_optimizer_comparison": native,
                "configured_lr": runner.alg.learning_rate,
                "loaded_group_lrs": [g["lr"] for g in runner.alg.optimizer.param_groups],
                "schedule": runner.alg.schedule,
                "actor_shape": [512, 270],
                "critic_shape": [512, 47],
                "same_observation_actor_outputs_exact": True,
                "native_actor_and_critic_weights_exact": True,
                "load_and_inference_rng_unchanged": True,
                "no_environment_step_or_optimizer_update": True,
                "hardware_qualified": False,
            }
            if support_yaw_audit is not None:
                report["support_yaw_audit"] = support_yaw_audit
            if yaw_change_audit is not None:
                report["yaw_change_audit"] = yaw_change_audit
            if soft_landing_audit is not None:
                report["soft_landing_audit"] = soft_landing_audit
            if exploration03_audit is not None:
                report["exploration03_audit"] = exploration03_audit
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
