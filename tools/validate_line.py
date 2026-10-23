"""Render real onboard RGB at six track poses and exercise camera/IMU/physics.

This is a zero-action integration check, not an evaluation of learned walking.
"""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("outputs/line_validation"))
    parser.add_argument("--armature", type=float)
    parser.add_argument("--kp", type=float)
    parser.add_argument("--kd", type=float)
    parser.add_argument("--physics-dt", type=float)
    parser.add_argument("--save-mjcf", type=str)
    args = parser.parse_args()

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from PIL import Image

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.arena import SPEC
    from doublefeet_rl.navigation import sample_centerline
    from doublefeet_rl.parameters import NO_LOAD_SPEED

    cfg, _ = resolve_task_config(
        "DoubleFeet-LineFollow-v0", "", overrides=["physics=newton_mjwarp"]
    )
    cfg.scene.num_envs = 6
    cfg.events.reset_base.params = {"randomize": False, "lateral_range": 0.0, "yaw_range": 0.0}
    cfg.observations.policy.enable_corruption = False
    for name in ("armature", "kp", "kd"):
        value = getattr(args, name)
        if value is not None:
            field = {"kp": "stiffness", "kd": "damping"}.get(name, name)
            setattr(cfg.scene.robot.actuators["motors"], field, value)
    if args.physics_dt is not None:
        cfg.sim.dt = args.physics_dt
        cfg.decimation = round(0.02 / args.physics_dt)
        cfg.sim.render_interval = 2 * cfg.decimation
    if args.save_mjcf:
        cfg.sim.physics.solver_cfg.save_to_mjcf = args.save_mjcf
    args.output.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        env = gym.make("DoubleFeet-LineFollow-v0", cfg=cfg).unwrapped
        try:
            obs, _ = env.reset()
            assert obs["policy"].shape == (6, 220)
            robot = env.scene["robot"]
            length, radius = SPEC.straight_length, SPEC.center_radius
            distances = torch.tensor(
                [0.15, length / 2, length + math.pi * radius / 4,
                 length + 3 * math.pi * radius / 4, 1.5 * length + math.pi * radius,
                 2 * length + 1.5 * math.pi * radius], device=env.device,
            )
            xy, yaw = sample_centerline(distances)
            pose = robot.data.default_root_pose.torch.clone()
            pose[:, :2] = xy
            pose[:, :3] += env.scene.env_origins
            pose[:, 3:7] = torch.stack(
                (torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin(), (yaw / 2).cos()), -1
            )
            robot.write_root_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(6, 6, device=env.device)
            )
            env.sim.forward()
            env.scene.update(0.04)
            env.scene["line_camera"].reset()
            command = env.command_manager.get_term("base_velocity")
            command.reset()
            command.compute(0.02)
            images = env.scene["line_camera"].data.output["rgb"].torch.cpu().numpy()
            captures = []
            for i, rgb in enumerate(images):
                if rgb.dtype != np.uint8:
                    rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
                filename = args.output / f"camera_{i}.png"
                Image.fromarray(rgb[..., :3]).save(filename)
                captures.append({
                    "image": str(filename), "distance_m": distances[i].item(),
                    "near_offset": command.near[i].item(), "far_offset": command.far[i].item(),
                    "confidence": command.confidence[i].item(),
                })
            report = {"captures": captures, "steps": args.steps, "trace": []}
            report["physics_dt"] = cfg.sim.dt
            report["motor_armature_kg_m2"] = cfg.scene.robot.actuators["motors"].armature
            terminations = {name: 0 for name in env.termination_manager.active_terms}
            max_joint_speed = 0.0
            for step in range(args.steps):
                obs, reward, terminated, truncated, _ = env.step(
                    torch.zeros(6, 10, device=env.device)
                )
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                for name in terminations:
                    terminations[name] += int(env.termination_manager.get_term(name).sum().item())
                speed = robot.data.joint_vel.torch.abs().amax().item()
                max_joint_speed = max(max_joint_speed, speed)
                if step < 10 or step % 25 == 0:
                    report["trace"].append({
                        "step": step, "joint_speed_max": speed,
                        "root_height": robot.data.root_link_pos_w.torch[:, 2].cpu().tolist(),
                        "gyro_max": env.scene["imu"].data.ang_vel_b.torch.abs().amax().item(),
                        "confidence": command.confidence.cpu().tolist(),
                        "done": (terminated | truncated).cpu().tolist(),
                    })
            report["terminations"] = terminations
            report["max_joint_speed_rad_s"] = max_joint_speed
            report["camera_passed"] = all(c["confidence"] >= 0.66 for c in captures)
            report["finite_observations"] = True
            (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            if not report["camera_passed"]:
                raise RuntimeError("Camera could not acquire the middle line at all test poses")
            if max_joint_speed > 2 * NO_LOAD_SPEED:
                raise RuntimeError("Zero-action joint speed exceeds twice the motor no-load speed")
            if any(value for name, value in terminations.items() if name != "time_out"):
                raise RuntimeError("Zero-action baseline fell or lost its line; inspect report.json")
        finally:
            env.close()


if __name__ == "__main__":
    main()
