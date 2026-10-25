"""Untrained fallen-pose dynamics audit; does not claim learned recovery or hardware safety."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a recovery probe")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    task = "DoubleFeet-Recovery-v0"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                overrides=["physics=newton_mjwarp"])
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = 8, 3400, 14.
    cfg.events.reset_base.params = {"tilt_range_deg": (90, 90), "easy_probability": 0.}
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            assert obs["policy"].shape == (8, 220)
            robot = env.scene["robot"]
            reset = env.event_manager.get_term_cfg("reset_base").func
            template_ids = reset.template_index.cpu().tolist()
            ready = env.reward_manager.get_term_cfg("stable")
            active = torch.ones(8, dtype=torch.bool, device=env.device)
            dwell = torch.zeros(8, device=env.device)
            max_dwell = dwell.clone()
            peak_torque, peak_speed, peak_contact = 0., 0., 0.
            snapshots = []
            for step in range(600):
                obs, reward, terminated, truncated, _ = wrapped.step(
                    torch.zeros(8, 10, device=env.device)
                )
                active &= ~(terminated | truncated)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                stable = ready.func(env, **ready.params).bool() & active
                dwell = torch.where(stable, dwell + env.step_dt, 0.)
                max_dwell = torch.maximum(max_dwell, dwell)
                motor = robot.actuators["motors"]
                peak_torque = max(peak_torque, float(motor.applied_effort.abs().max()))
                peak_speed = max(peak_speed, float(robot.data.joint_vel.torch.abs().max()))
                forces = env.scene["contact_forces"].data.net_normal_forces_w.torch
                peak_contact = max(peak_contact, float(forces.norm(dim=-1).max()))
                if step in (0, 49, 149, 299, 599):
                    height = robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
                    snapshots.append({"seconds": (step + 1) * env.step_dt,
                                      "tilt_rad": torch.acos(
                                          (-robot.data.projected_gravity_b.torch[:, 2])
                                          .clamp(-1, 1)).cpu().tolist(),
                                      "base_height_m": height.cpu().tolist(),
                                      "first_episode_active": active.cpu().tolist()})
            assert peak_torque <= 1.667132, peak_torque
            report = {"task": task, "seed": 3400, "template_ids": template_ids,
                      "snapshots": snapshots, "peak_torque_Nm": peak_torque,
                      "peak_joint_speed_rad_s": peak_speed, "peak_body_contact_N": peak_contact,
                      "zero_action_max_standing_dwell_s": max_dwell.cpu().tolist(),
                      "survivors": int(active.sum()), "physics_finite": True,
                      "motor_ratings_preserved": True, "recovery_qualified": False,
                      "hardware_qualified": False, "controller": "zero_action",
                      "caveat": "Payload intrinsic inertia and physical envelope remain unmeasured"}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
