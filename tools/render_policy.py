"""Headless external-camera replay for inspecting actual learned foot motion.

Records a GIF or streaming MP4 and sparse PNGs; stops at first failure, never trains.
The observer camera is not an observation and does not control the robot.
"""

import argparse
import importlib.metadata
import json
import math
import shutil
from dataclasses import fields
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="DoubleFeet-SmoothWalk-v1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", choices=("whole", "feet"), default="whole")
    parser.add_argument("--format", choices=("gif", "mp4"), default="gif")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    maximum_seconds = 180 if args.format == "mp4" else 30
    if not 0 < args.seconds <= maximum_seconds:
        parser.error(f"Record between 0 and {maximum_seconds} seconds for {args.format}")
    if args.format == "mp4" and shutil.which("ffmpeg") is None:
        parser.error("MP4 recording requires an installed ffmpeg with libx264")
    args.output.mkdir(parents=True, exist_ok=False)

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from PIL import Image
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.video import VideoWriter

    cfg, agent = resolve_task_config(
        args.task,
        "rsl_rl_cfg_entry_point",
        play_mode=True,
        overrides=["physics=newton_mjwarp", *args.override],
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    original_scene_type = type(cfg.scene)

    @configclass
    class ReplaySceneCfg(original_scene_type):
        observer: CameraCfg | None = None

    cfg.scene = ReplaySceneCfg(
        **{f.name: getattr(cfg.scene, f.name) for f in fields(cfg.scene) if f.init}
    )
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.episode_length_s = args.seconds + 1
    # Native play_mode may enable command arrows; keep the feet unobscured.
    cfg.commands.base_velocity.debug_vis = False
    cfg.commands.gait.debug_vis = False
    cfg.scene.observer = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Observer",
        update_period=0.04,
        width=640,
        height=480,
        data_types=["rgb"],
        spawn=PinholeCameraCfg(
            focal_length=18.0,
            horizontal_aperture=24.0,
            clipping_range=(0.02, 10.0),
        ),
        renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
    )
    cfg.sim.render_interval = 2 * cfg.decimation
    frames = []
    frame_count = 0
    video = None
    trace = []
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            env = wrapped.unwrapped
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            from tools.inference_loading import load_inference_checkpoint

            load_inference_checkpoint(runner, args.checkpoint)
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            env.command_manager.get_term("base_velocity").set_debug_vis(False)
            camera = env.scene["observer"]
            if args.format == "mp4":
                video = VideoWriter(args.output / "replay.mp4", 640, 480, 25)
            robot = env.scene["robot"]
            eye = [0.26, -0.36, -0.02] if args.view == "feet" else [0.30, -0.40, 0.16]
            target = [0.0, 0.0, -0.14] if args.view == "feet" else [0.0, 0.0, -0.06]
            eye_offset = torch.tensor([eye], device=env.device)
            target_offset = torch.tensor([target], device=env.device)
            with torch.inference_mode():
                for step in range(math.ceil(args.seconds / env.step_dt)):
                    obs, reward, dones, _ = wrapped.step(policy(obs))
                    if not torch.isfinite(reward).all():
                        raise RuntimeError("Nonfinite replay")
                    if dones.any():
                        trace.append(
                            {
                                "time_s": (step + 1) * env.step_dt,
                                "failed": True,
                                "termination_reasons": [
                                    name for name in env.termination_manager.active_terms
                                    if env.termination_manager.get_term(name)[0].item()
                                ],
                            }
                        )
                        break
                    if step % 2 == 1:
                        root = robot.data.root_link_pos_w.torch
                        snapshot = (frame_count + 1) % 10 == 1
                        line_data = {}
                        # Read the policy camera BEFORE forcing an observer render.
                        # These are diagnostics only; never fed back to the actor.
                        if snapshot and "LineFollow" in args.task:
                            command = env.command_manager.get_term("base_velocity")
                            line_data = {
                                "velocity_command": command.command[0].cpu().tolist(),
                                "image_near": float(command.near[0]),
                                "image_far": float(command.far[0]),
                                "pursuit_image_far": float(command.pursuit_image_far[0]),
                                "image_confidence": float(command.confidence[0]),
                                "line_lost_time_s": float(command.lost_time[0]),
                                "ground_target_xy": command.ground_target_xy[0].cpu().tolist(),
                                "ground_target_valid": bool(command.ground_target_valid[0]),
                                "camera_position_world": env.scene["line_camera"].data.pos_w
                                .torch[0].cpu().tolist(),
                                "root_quat_xyzw": robot.data.root_link_quat_w.torch[0]
                                .cpu().tolist(),
                                "body_velocity": robot.data.root_link_lin_vel_b.torch[0]
                                .cpu().tolist(),
                                "body_angular_velocity": robot.data.root_link_ang_vel_b.torch[0]
                                .cpu().tolist(),
                            }
                            line_rgb = env.scene["line_camera"].data.output["rgb"].torch[
                                0, ..., :3
                            ].clone().cpu().numpy()
                            if line_rgb.dtype != np.uint8:
                                line_rgb = (line_rgb.clip(0, 1) * 255).astype(np.uint8)
                            Image.fromarray(line_rgb).save(
                                args.output / f"line_frame_{frame_count + 1:04d}.png"
                            )
                        camera.set_world_poses_from_view(root + eye_offset, root + target_offset)
                        camera.update(0.04, force_recompute=True)
                        rgb = camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                        if rgb.dtype != np.uint8:
                            rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
                        frame = Image.fromarray(rgb)
                        if video:
                            video.write(rgb.tobytes())
                        else:
                            frames.append(frame)
                        frame_count += 1
                        if snapshot:
                            frame.save(args.output / f"frame_{frame_count:04d}.png")
                            trace.append(
                                {
                                    "time_s": (step + 1) * env.step_dt,
                                    "root_xyz": root[0].cpu().tolist(),
                                    "joint_q": robot.data.joint_pos.torch[0].cpu().tolist(),
                                    **line_data,
                                }
                            )
            if not frame_count:
                raise RuntimeError("No frame recorded before failure")
            if video:
                video.close()
            else:
                frames[0].save(
                    args.output / "replay.gif", save_all=True, append_images=frames[1:],
                    duration=40, loop=0,
                )
            (args.output / "replay.json").write_text(
                json.dumps(
                    vars(args)
                    | {"output": str(args.output), "trace": trace, "frames": frame_count},
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("REPLAY", args.output, "frames", frame_count, flush=True)
        finally:
            try:
                if video:
                    video.abort()
            finally:
                wrapped.close()


if __name__ == "__main__":
    main()
