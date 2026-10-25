"""Untrained fallen-pose dynamics audit; does not claim learned recovery or hardware safety."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settled-poses", type=Path)
    parser.add_argument("--settled-poses-sha256")
    parser.add_argument(
        "--upright",
        action="store_true",
        help="Zero-action check that the standing gate is actually reachable",
    )
    parser.add_argument("--holding", action="store_true", help="Probe the separate v1 holding task")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a recovery probe")
    if bool(args.settled_poses) != bool(args.settled_poses_sha256):
        parser.error("Both settled-poses path and SHA256 required")
    if args.upright and args.settled_poses:
        parser.error("Upright diagnostic and settled fallen starts are separate probes")
    if args.holding and not args.settled_poses:
        parser.error("Holding preflight requires the settled-pose artifact")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import JOINT_NAMES
    from tools.train_payload import sha

    task = "DoubleFeet-SettledRecovery-v0" if args.settled_poses else "DoubleFeet-Recovery-v0"
    if args.holding:
        task = "DoubleFeet-SettledRecovery-v1"
    cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = 8, 3400, 14.0
    cfg.events.reset_base.params = {
        "tilt_range_deg": (90, 90),
        "easy_probability": 0.0,
        "cycle_templates": True,
    }
    if args.upright:
        cfg.events.reset_base.params["tilt_range_deg"] = (0, 0)
    if args.settled_poses:
        cfg.events.reset_base.params = {
            "pose_file": str(args.settled_poses.resolve()),
            "pose_sha256": args.settled_poses_sha256,
            "standing_probability": 0.0,
            "cycle_templates": True,
        }
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (8, 220)
            robot = env.scene["robot"]
            joint_ids, _ = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
            reset = env.event_manager.get_term_cfg("reset_base").func
            template_ids = reset.template_index.cpu().tolist()
            ready = env.reward_manager.get_term_cfg("stable")
            active = torch.ones(8, dtype=torch.bool, device=env.device)
            dwell = torch.zeros(8, device=env.device)
            max_dwell = dwell.clone()
            peak_torque, peak_speed, peak_contact = 0.0, 0.0, 0.0
            late_speed, late_contact = 0.0, 0.0
            snapshots = []
            for step in range(600):
                obs, reward, terminated, truncated, _ = wrapped.step(
                    torch.zeros(8, 10, device=env.device)
                )
                active &= ~(terminated | truncated)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                stable = ready.func(env, **ready.params).bool() & active
                dwell = torch.where(stable, dwell + env.step_dt, 0.0)
                max_dwell = torch.maximum(max_dwell, dwell)
                motor = robot.actuators["motors"]
                peak_torque = max(peak_torque, float(motor.applied_effort.abs().max()))
                peak_speed = max(peak_speed, float(robot.data.joint_vel.torch.abs().max()))
                forces = env.scene["contact_forces"].data.net_normal_forces_w.torch
                peak_contact = max(peak_contact, float(forces.norm(dim=-1).max()))
                if step >= 400:
                    late_speed = max(late_speed, float(robot.data.joint_vel.torch.abs().max()))
                    late_contact = max(late_contact, float(forces.norm(dim=-1).max()))
                if step in (0, 49, 149, 299, 599):
                    height = robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
                    snapshots.append(
                        {
                            "seconds": (step + 1) * env.step_dt,
                            "tilt_rad": torch.acos(
                                (-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)
                            )
                            .cpu()
                            .tolist(),
                            "base_height_m": height.cpu().tolist(),
                            "first_episode_active": active.cpu().tolist(),
                        }
                    )
            assert peak_torque <= 1.667132, peak_torque
            settled_states = []
            for i in range(8):
                q = robot.data.joint_pos.torch[i, joint_ids]
                qd = robot.data.joint_vel.torch[i, joint_ids]
                velocity = robot.data.root_vel_w.torch[i]
                settled_states.append(
                    {
                        "initial_template": template_ids[i],
                        "position": (robot.data.root_link_pos_w.torch[i] - env.scene.env_origins[i])
                        .cpu()
                        .tolist(),
                        "quat_xyzw": robot.data.root_link_quat_w.torch[i].cpu().tolist(),
                        "joint_position": q.cpu().tolist(),
                        "joint_velocity": qd.cpu().tolist(),
                        "base_velocity": velocity.cpu().tolist(),
                        "gravity_body": robot.data.projected_gravity_b.torch[i].cpu().tolist(),
                        "stationary": bool(
                            qd.abs().max() < 0.05
                            and velocity[:3].norm() < 0.01
                            and velocity[3:].norm() < 0.05
                            and active[i]
                        ),
                    }
                )
            report = {
                "task": task,
                "seed": 3400,
                "template_ids": template_ids,
                "upright_start_diagnostic": args.upright,
                "target_slew_limit_rad_s": cfg.actions.joint_pos.max_target_rate,
                "snapshots": snapshots,
                "peak_torque_Nm": peak_torque,
                "peak_joint_speed_rad_s": peak_speed,
                "peak_body_contact_N": peak_contact,
                "last4s_peak_joint_speed_rad_s": late_speed,
                "last4s_peak_body_contact_N": late_contact,
                "settled_states": settled_states,
                "joint_order": list(JOINT_NAMES),
                "payload_sha256": sha(cfg.scene.robot.spawn.usd_path),
                "zero_action_max_standing_dwell_s": max_dwell.cpu().tolist(),
                "survivors": int(active.sum()),
                "physics_finite": True,
                "motor_ratings_preserved": True,
                "recovery_qualified": False,
                "hardware_qualified": False,
                "controller": "zero_action",
                "caveat": "Payload intrinsic inertia and physical envelope remain unmeasured",
            }
            if args.settled_poses:
                report["settled_poses_sha256"] = args.settled_poses_sha256
                report["initialization_qualified"] = (
                    bool(active.all())
                    and peak_speed < 1.0
                    and peak_contact < 100.0
                    and not bool((max_dwell >= 2).any())
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
