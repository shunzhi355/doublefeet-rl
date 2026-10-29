"""Bounded first-episode evaluation: no learning, no rewards used for acceptance.

Failed environments auto-reset internally, but subsequent episodes are excluded.
This avoids calling repeated short recoveries a successful continuous traversal.
"""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="DoubleFeet-SmoothWalk-v1")
    parser.add_argument("--checkpoint")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--observation-noise", action="store_true")
    parser.add_argument("--initial-state-audit", action="store_true",
                        help="Read-only postreset state/actor/Torch-RNG evidence for pairing")
    parser.add_argument("--camera-trace-dir", type=Path,
                        help="Optional first-episode RGB/diagnostic snapshots every 0.4 s")
    parser.add_argument("--motion-trace", type=Path,
                        help="Export existing metric buffers after evaluation; never feedback")
    parser.add_argument("--frame-state-trace", action="store_true",
                        help="Opt-in cached root frame buffers in --motion-trace; diagnostic only")
    parser.add_argument("--visual-controller-trace", action="store_true",
                        help="Opt-in existing command/filter buffers at50Hz; diagnostic only")
    parser.add_argument("--camera-capture-pose-trace", action="store_true",
                        help="Copy camera/renderer pose caches and SDK clocks; diagnostic only")
    parser.add_argument("--weight-transfer-probe", action="store_true")
    parser.add_argument("--probe-roll", type=float, default=0.10)
    parser.add_argument("--contact-force-mode", choices=("off", "on"),
                        help="Explicit paired diagnostic only; preserve original numeric gates")
    parser.add_argument("--contact-force-trace", type=Path,
                        help="Fresh500Hz .npz sibling for the explicit contact-force diagnostic")
    args = parser.parse_args()
    if args.seconds <= 1 or args.num_envs < 1:
        parser.error("Need seconds > 1 and at least one environment")
    if args.output.exists():
        parser.error("Refusing to overwrite an existing evaluation")
    if bool(args.contact_force_mode) != bool(args.contact_force_trace):
        parser.error("Contact-force mode and trace must be supplied together")
    if args.contact_force_mode:
        from tools.motion_trace import validate_destination

        validate_destination(args.contact_force_trace, args.output)
        if (args.task != 'DoubleFeet-MemoryRobustWalk-v5' or args.seconds != 30
                or args.num_envs != 16 or not args.checkpoint or not args.observation_noise
                or not args.initial_state_audit or not args.motion_trace
                or args.contact_force_trace.resolve() == args.motion_trace.resolve()):
            parser.error('Contact-force diagnostics require checkpoint,v5 mixed walk,16 worlds,30s, '
                         'actor noise,initial audit and separate policy/physics traces')
    if args.motion_trace:
        from tools.motion_trace import FRAME_WIDTHS, validate_destination

        validate_destination(args.motion_trace, args.output)
    if args.frame_state_trace and not args.motion_trace:
        parser.error("Frame-state diagnostics require an explicit --motion-trace")
    if args.visual_controller_trace and not (args.motion_trace and "LineFollow" in args.task):
        parser.error("Visual controller trace requires a line task and --motion-trace")
    if args.camera_capture_pose_trace and not (args.camera_trace_dir and args.frame_state_trace):
        parser.error("Camera pose diagnostics require --camera-trace-dir and --frame-state-trace")
    if args.camera_trace_dir:
        if "LineFollow" not in args.task:
            parser.error("Camera trace requires a line-follow task")
        if args.camera_trace_dir.exists():
            parser.error("Refusing to overwrite a camera trace")
    if args.weight_transfer_probe and args.checkpoint:
        parser.error("Choose a checkpoint OR the untrained diagnostic probe")
    if not 0 < args.probe_roll <= 0.20:
        parser.error("Probe ankle amplitude must be between 0 and 0.20 rad")
    if not args.weight_transfer_probe and args.probe_roll != 0.10:
        parser.error("--probe-roll requires --weight-transfer-probe")

    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.arena import SPEC
    from doublefeet_rl.assets.robot import MODEL
    from doublefeet_rl.evaluation import (
        contact_speed_metrics,
        foot_phase_metrics,
        line_failures,
        stage_failures,
    )
    from doublefeet_rl.gait_math import weight_transfer_probe
    from doublefeet_rl.navigation import centerline_distance, track_projection
    from doublefeet_rl.parameters import JOINT_NAMES
    from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height, sole_state

    cfg, agent = resolve_task_config(
        args.task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *args.override]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.observations.policy.enable_corruption = args.observation_noise
    cfg.episode_length_s = args.seconds + 1  # don't mistake timeout for full-lap success
    if args.contact_force_mode and cfg.events.push_robot is not None:
        parser.error('Disable old root-velocity pushes explicitly for both contact-force members')
    is_line = "LineFollow" in args.task
    steps = math.ceil(args.seconds / (cfg.sim.dt * cfg.decimation))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.camera_trace_dir:
        from PIL import Image

        args.camera_trace_dir.mkdir(parents=True, exist_ok=False)
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        contact_audit = None
        try:
            env = wrapped.unwrapped
            policy = None
            policy_loading = None
            if args.checkpoint:
                from tools.inference_loading import load_inference_checkpoint

                runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
                policy_loading = load_inference_checkpoint(runner, args.checkpoint)
                policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            initial_audit = None
            if args.initial_state_audit:
                from tools.audit_feedback_timing import snapshot_feedback_initial

                initial_audit = snapshot_feedback_initial(env, obs)
            initial_controller = controller_config = None
            if args.visual_controller_trace:
                from tools.visual_controller_trace import (
                    CONTROLLER_WIDTHS,
                    controller_parameters,
                    controller_snapshot,
                )

                line_command = env.command_manager.get_term("base_velocity")
                initial_controller = {k: v.clone().cpu().tolist()
                                      for k, v in controller_snapshot(line_command).items()}
                controller_config = controller_parameters(line_command.cfg)
            robot = env.scene["robot"]
            action = env.action_manager.get_term("joint_pos")
            initial_domain = None
            if hasattr(action, "transport"):
                material = env.event_manager.get_term_cfg("physics_material").func
                motor = robot.actuators["motors"]
                # Pinned rc1 manager has no public per-term getter. Read only;
                # never compute observations here (that could advance history).
                policy_terms = dict(zip(env.observation_manager.active_terms["policy"],
                                        env.observation_manager._group_obs_term_cfgs["policy"],
                                        strict=True))
                initial_domain = {
                    "scope": "First-episode actual sampled parameters, indexed by environment",
                    "contact_mu": material.sampled_mu.cpu().tolist(),
                    "base_mass_kg": robot.data.body_mass.torch[
                        :, robot.body_names.index("base_link")].cpu().tolist(),
                    "action_delay_steps": action.transport.delay.cpu().tolist(),
                    "measurement_delay_steps": {
                        name: policy_terms[name].func.buffer.delay.cpu().tolist()
                        for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
                    },
                    "actuator_parameters": {
                        name: getattr(motor, name).cpu().tolist()
                        for name in ("stiffness", "damping", "motor_effort_limit",
                                     "motor_velocity_limit")
                    },
                }
                if material.lower_mu_cohort is not None:
                    initial_domain["lower_mu_cohort"] = material.lower_mu_cohort.cpu().tolist()
                    initial_domain["nominal_cohort"] = env._robust_nominal_cohort.cpu().tolist()
                    initial_domain["friction_split"] = cfg.events.physics_material.params[
                        "stratify_at"]
                if getattr(cfg, "imu_action_lag_focus", False):
                    initial_domain["imu_action_lag_focus_cohort"] = (
                        env._robust_imu_action_lag_cohort.cpu().tolist())
                    initial_domain["nominal_cohort"] = env._robust_nominal_cohort.cpu().tolist()
            slide = env.reward_manager.get_term_cfg("slide").params
            sensor = env.scene.sensors[slide["sensor_cfg"].name]
            active = torch.ones(args.num_envs, device=env.device, dtype=torch.bool)
            end_time = torch.full((args.num_envs,), args.seconds, device=env.device)
            reasons = [[] for _ in range(args.num_envs)]
            xy = robot.data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
            arc_previous = centerline_distance(xy)
            progress = torch.zeros_like(end_time)
            previous_target = action.processed_actions.clone()
            push_term = None
            if cfg.events.push_robot is not None:
                candidate = env.event_manager.get_term_cfg("push_robot").func
                if hasattr(candidate, "last_delta"):
                    push_term = candidate
            names = (
                "speed",
                "speed_error",
                "cross_track",
                "cross_track_signed",
                "yaw_error",
                "yaw_rate",
                "roll",
                "lateral_speed",
                "raw",
                "q",
                "qdot",
                "target",
                "target_delta",
                "contact",
                "slip",
                "foot_height",
                "minimum_clearance",
                "confidence",
                "desired_contact",
                "mask",
                "first_active",
                "tilt",
                "base_height",
                "push_count",
                "push_delta",
            )
            if args.frame_state_trace:
                names += tuple(FRAME_WIDTHS)
            if args.visual_controller_trace:
                names += tuple(CONTROLLER_WIDTHS)
            history = {name: [] for name in names}
            camera_trace, next_trace_time = [], 0.0
            max_applied_target_step = 0.0
            force_receipt = None
            if args.contact_force_mode:
                from tools.contact_force_trace import ContactForceTrace

                contact_audit = ContactForceTrace(env, args.contact_force_mode).__enter__()
            with torch.inference_mode():
                for step in range(steps):
                    alive_before = active.clone()
                    raw = (
                        policy(obs) if policy else torch.zeros(args.num_envs, 10, device=env.device)
                    )
                    if args.weight_transfer_probe:
                        gait = env.command_manager.get_term("gait")
                        targets = weight_transfer_probe(
                            gait.phase, gait.command[:, 1], roll_amplitude=args.probe_roll
                        )
                        raw = (targets - action._offset) / action._scale
                    if contact_audit is not None:
                        contact_audit.before_step(step, active)
                    obs, reward, dones, _ = wrapped.step(raw)
                    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                        raise RuntimeError("Nonfinite evaluation state")
                    for i in (dones.bool() & active).nonzero(as_tuple=True)[0].cpu().tolist():
                        end_time[i] = (step + 1) * env.step_dt
                        reasons[i] = [
                            name
                            for name in env.termination_manager.active_terms
                            if env.termination_manager.get_term(name)[i].item()
                        ]
                    active &= ~dones.bool()
                    if active.any():
                        max_applied_target_step = max(
                            max_applied_target_step,
                            float((action.processed_actions - previous_target)[active].abs().max()),
                        )
                    command = env.command_manager.get_command("base_velocity")
                    xy = robot.data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
                    if is_line:
                        _, tangent, error = track_projection(xy)
                        speed = (robot.data.root_link_lin_vel_w.torch[:, :2] * tangent).sum(-1)
                        arc = centerline_distance(xy)
                        ds = (
                            torch.remainder(
                                arc - arc_previous + SPEC.centerline_length / 2,
                                SPEC.centerline_length,
                            )
                            - SPEC.centerline_length / 2
                        )
                        progress += ds * active
                        arc_previous.copy_(arc)
                        target_speed = torch.full_like(speed, 0.06)
                        confidence = env.command_manager.get_term("base_velocity").confidence
                    else:
                        speed = robot.data.root_link_lin_vel_b.torch[:, 0]
                        error = torch.zeros_like(speed)
                        target_speed = command[:, 0]
                        progress += speed * env.step_dt * active
                        confidence = torch.ones_like(speed)
                    foot_pos, foot_vel = sole_state(env, slide["asset_cfg"], slide["offsets"])
                    force = sensor.data.net_normal_forces_w.torch[:, slide["sensor_cfg"].body_ids]
                    values = {
                        "speed": speed,
                        "speed_error": speed - target_speed,
                        "cross_track": error.abs(),
                        "cross_track_signed": error,
                        "yaw_error": robot.data.root_link_ang_vel_b.torch[:, 2] - command[:, 2],
                        "yaw_rate": robot.data.root_link_ang_vel_b.torch[:, 2],
                        "roll": torch.atan2(
                            -robot.data.projected_gravity_b.torch[:, 1],
                            -robot.data.projected_gravity_b.torch[:, 2],
                        ),
                        "lateral_speed": robot.data.root_link_lin_vel_b.torch[:, 1],
                        "raw": raw,
                        "q": robot.data.joint_pos.torch[:, action._joint_ids],
                        "qdot": robot.data.joint_vel.torch[:, action._joint_ids],
                        "target": action.processed_actions,
                        "target_delta": action.processed_actions - previous_target,
                        "contact": force.norm(dim=-1) > 0.5,
                        "slip": foot_vel[..., :2].norm(dim=-1),
                        "foot_height": foot_pos[..., 2] - env.scene.env_origins[:, 2:3],
                        "minimum_clearance": sole_minimum_height(
                            env, slide["asset_cfg"], slide["offsets"], MODEL["foot_sole_box_sizes"]
                        ),
                        "desired_contact": env.command_manager.get_term("gait").desired_contact,
                        "confidence": confidence,
                        "mask": active & alive_before & ((step + 1) * env.step_dt > 1.0),
                        "first_active": active & alive_before,
                        "tilt": torch.acos((-robot.data.projected_gravity_b.torch[:, 2])
                                           .clamp(-1, 1)),
                        "base_height": robot.data.root_link_pos_w.torch[:, 2]
                        - env.scene.env_origins[:, 2],
                        "push_count": push_term.count if push_term else torch.zeros_like(speed),
                        "push_delta": push_term.last_delta if push_term else
                        torch.zeros(args.num_envs, 6, device=env.device),
                    }
                    if args.frame_state_trace:
                        # These robot buffers/commands were already read by rewards,
                        # observations and metrics. Never fetch an extra IMU/camera sample.
                        values.update(
                            frame_root_position=robot.data.root_link_pos_w.torch
                            - env.scene.env_origins,
                            frame_root_quaternion_xyzw=robot.data.root_link_quat_w.torch,
                            frame_linear_velocity_w=robot.data.root_link_lin_vel_w.torch,
                            frame_linear_velocity_b=robot.data.root_link_lin_vel_b.torch,
                            frame_legacy_linear_velocity_b=robot.data.root_lin_vel_b.torch,
                            frame_angular_velocity_w=robot.data.root_link_ang_vel_w.torch,
                            frame_angular_velocity_b=robot.data.root_link_ang_vel_b.torch,
                            frame_gravity_b=robot.data.projected_gravity_b.torch,
                            frame_command=command,
                        )
                    if args.visual_controller_trace:
                        values.update(controller_snapshot(line_command))
                    for name, value in values.items():
                        history[name].append(value.clone())
                    time_s = (step + 1) * env.step_dt
                    if (args.camera_trace_dir and active.any()
                            and env.common_step_counter % 2 == 0
                            and time_s >= next_trace_time):
                        # Read on the command's scheduled image step, never force
                        # a render or feed these diagnostic world values back.
                        camera = env.scene["line_camera"]
                        line = env.command_manager.get_term("base_velocity")
                        rgb = camera.data.output["rgb"].torch
                        gravity = env.scene["ahrs_reference"].data.projected_gravity_b.torch
                        if args.camera_capture_pose_trace:
                            from tools.camera_pose_trace import snapshot_camera_cache

                            camera_cache = snapshot_camera_cache(camera, env.scene.env_origins)
                        for i in active.nonzero(as_tuple=True)[0].cpu().tolist():
                            name = f"env{i:02d}_step{step + 1:05d}.png"
                            pixels = rgb[i, ..., :3]
                            if pixels.dtype != torch.uint8:
                                pixels = (pixels.clamp(0, 1) * 255).to(torch.uint8)
                            Image.fromarray(pixels.cpu().numpy()).save(args.camera_trace_dir / name)
                            camera_trace.append({
                                "env": i, "time_s": time_s, "image": name,
                                "root_xyz": (robot.data.root_link_pos_w.torch[i]
                                             - env.scene.env_origins[i]).cpu().tolist(),
                                "root_quat_xyzw": robot.data.root_link_quat_w.torch[i]
                                .cpu().tolist(),
                                "gravity_body": gravity[i].cpu().tolist(),
                                "image_near": float(line.near[i]),
                                "image_far": float(line.far[i]),
                                "pursuit_image_far": float(line.pursuit_image_far[i]),
                                # Tracker buffers only: no extra camera fetch or
                                # detection pass. Invalid ROIs retain their last
                                # valid centre, so validity must accompany it.
                                "roi_last_valid_centers": line.tracker.previous[i]
                                .cpu().tolist(),
                                "roi_valid": line.tracker.last_valid[i].cpu().tolist(),
                                "roi_acquired": line.tracker.has_track[i].cpu().tolist(),
                                "confidence": float(line.confidence[i]),
                                "lost_time_s": float(line.lost_time[i]),
                                "command": line.command[i].cpu().tolist(),
                                "ground_target_xy": line.ground_target_xy[i].cpu().tolist(),
                                "ground_target_valid": bool(line.ground_target_valid[i]),
                                "camera_intrinsic": camera.data.intrinsic_matrices.torch[i]
                                .cpu().tolist(),
                                "camera_position_body_m": list(camera.cfg.offset.pos),
                                "camera_quaternion_xyzw": list(camera.cfg.offset.rot),
                                "nominal_base_height_m": line.cfg.nominal_base_height_m,
                                "image_size": [int(rgb.shape[2]), int(rgb.shape[1])],
                                "far_pixel_row": round(line.tracker.rows[-1]*(rgb.shape[1]-1)),
                            })
                            if args.camera_capture_pose_trace:
                                camera_trace[-1]["camera_cache"] = {
                                    key: value[i].cpu().tolist()
                                    for key, value in camera_cache.items()
                                }
                            if line.visual_integrator is not None:
                                camera_trace[-1]["visual_integral"] = {
                                    "error_m": float(line.visual_error[i]),
                                    "valid": bool(line.visual_error_valid[i]),
                                    "filtered_error_m": float(
                                        line.visual_integrator.filtered_error[i]),
                                    "yaw_bias_rad_s": float(line.visual_integrator.bias[i]),
                                }
                            if args.visual_controller_trace:
                                camera_trace[-1].update(
                                    pursuit_target_pixel=float(line.pursuit_target_pixel[i]),
                                    pursuit_target_roi=line.cfg.pursuit_target_roi,
                                    pursuit_pixel_row=round(line.tracker.rows[
                                        line.cfg.pursuit_target_roi]*(rgb.shape[1]-1)),
                                )
                            if line.cfg.pursuit_body_yaw_compensation:
                                camera_trace[-1]["heading_body_conversion"] = {
                                    "heading_yaw_rate": float(line.heading_yaw_rate[i]),
                                    "body_yaw_target": float(line.body_yaw_target[i]),
                                    "pitch_rate": float(line.heading_pitch_rate[i]),
                                    "gravity_body": line.heading_gravity[i].cpu().tolist(),
                                    "valid": bool(line.heading_conversion_valid[i]),
                                }
                        next_trace_time = time_s + 0.4 - 1e-6
                    previous_target.copy_(action.processed_actions)
                    if policy:
                        policy.reset(dones)
                    if (step + 1) % 1000 == 0:
                        print(f"EVAL {step + 1}/{steps}: alive={active.sum().item()}", flush=True)
                    if not active.any():
                        break
            if contact_audit is not None:
                force_receipt = contact_audit.export(args.contact_force_trace)
                contact_audit.close()
            h = {name: torch.stack(value) for name, value in history.items()}
            mask = h.pop("mask")
            sampled = {name: value[mask] for name, value in h.items()}
            if not mask.any():
                report = {"accepted": False, "error": "No survivors beyond first second"}
            else:

                def number(value):
                    return round(float(value), 6)

                s = sampled
                contact = s["contact"].float()
                joints = {}
                for i, name in enumerate(JOINT_NAMES):
                    joints[name] = {
                        "angle_mean_deg": number(s["q"][:, i].mean() * 180 / math.pi),
                        "angle_std_deg": number(s["q"][:, i].std() * 180 / math.pi),
                        "raw_clip_fraction": number((s["raw"][:, i].abs() >= 1).float().mean()),
                        # Diagnostic only; acceptance still uses the unchanged clip gate.
                        "raw_mean": number(s["raw"][:, i].mean()),
                        "raw_std": number(s["raw"][:, i].std(unbiased=False)),
                        "raw_abs_p95": number(s["raw"][:, i].abs().quantile(0.95)),
                        "raw_abs_max": number(s["raw"][:, i].abs().max()),
                        "target_step_max_deg": number(
                            s["target_delta"][:, i].abs().max() * 180 / math.pi
                        ),
                        "joint_speed_p95_rad_s": number(
                            torch.quantile(s["qdot"][:, i].abs(), 0.95)
                        ),
                        "joint_speed_max_rad_s": number(s["qdot"][:, i].abs().max()),
                    }
                report = {
                    "accepted": False,
                    "mean_speed_m_s": number(s["speed"].mean()),
                    "mean_command_speed_m_s": number((s["speed"] - s["speed_error"]).mean()),
                    "speed_rmse_m_s": number(s["speed_error"].square().mean().sqrt()),
                    "cross_track_mean_m": number(s["cross_track"].mean()),
                    "cross_track_signed_mean_m": number(s["cross_track_signed"].mean()),
                    "cross_track_p95_m": number(torch.quantile(s["cross_track"], 0.95)),
                    "yaw_rate_rmse_rad_s": number(s["yaw_error"].square().mean().sqrt()),
                    "mean_yaw_rate_rad_s": number(s["yaw_rate"].mean()),
                    "body_roll_p95_deg": number(s["roll"].abs().quantile(0.95) * 180 / math.pi),
                    "lateral_speed_rms_m_s": number(s["lateral_speed"].square().mean().sqrt()),
                    "mean_command_yaw_rate_rad_s": number((s["yaw_rate"] - s["yaw_error"]).mean()),
                    "feet_phase": foot_phase_metrics(
                        s["contact"], s["desired_contact"], s["foot_height"], s["minimum_clearance"]
                    ),
                    "camera_valid_fraction": number((s["confidence"] >= 0.6666).float().mean()),
                    "raw_clip_fraction": number((s["raw"].abs() >= 1).float().mean()),
                    "contact_reference_slip_m_s": number(
                        (s["slip"] * contact).sum() / contact.sum().clamp_min(1)
                    ),
                    "both_feet_contact_fraction": number(contact.prod(-1).mean()),
                    "contact_speed_by_support": contact_speed_metrics(
                        s["speed"], s["speed_error"], s["contact"]
                    ),
                    "contact_phase_agreement": number(
                        ((s["desired_contact"] >= 0.5) == s["contact"]).float().mean()
                    ),
                    "joints": joints,
                    "max_applied_target_step_rad": max_applied_target_step,
                    "target_rate_pass": max_applied_target_step
                    <= (
                        getattr(cfg.actions.joint_pos, "max_target_rate", 2.0) * env.step_dt + 1e-5
                    ),
                }
                # Judge EACH starting pose; aggregate means must not hide failures.
                per_environment = []
                for i in range(args.num_envs):
                    valid = mask[:, i]
                    if not valid.any():
                        per_environment.append(
                            {
                                "index": i,
                                "stage_failures": ["no_samples"],
                                "line_failures": ["no_samples"],
                            }
                        )
                        continue
                    sample = {key: value[:, i][valid] for key, value in h.items()}
                    contact_i = sample["contact"].float()
                    metric = {
                        "index": i,
                        "mean_speed_m_s": number(sample["speed"].mean()),
                        "mean_command_speed_m_s": number(
                            (sample["speed"] - sample["speed_error"]).mean()
                        ),
                        "speed_rmse_m_s": number(sample["speed_error"].square().mean().sqrt()),
                        "yaw_rate_rmse_rad_s": number(sample["yaw_error"].square().mean().sqrt()),
                        "mean_yaw_rate_rad_s": number(sample["yaw_rate"].mean()),
                        "mean_command_yaw_rate_rad_s": number(
                            (sample["yaw_rate"] - sample["yaw_error"]).mean()
                        ),
                        "feet_phase": foot_phase_metrics(
                            sample["contact"],
                            sample["desired_contact"],
                            sample["foot_height"],
                            sample["minimum_clearance"],
                        ),
                        "cross_track_mean_m": number(sample["cross_track"].mean()),
                        "cross_track_signed_mean_m": number(sample["cross_track_signed"].mean()),
                        "cross_track_p95_m": number(torch.quantile(sample["cross_track"], 0.95)),
                        "raw_clip_fraction": number((sample["raw"].abs() >= 1).float().mean()),
                        "joint_clip_fractions": (sample["raw"].abs() >= 1)
                        .float()
                        .mean(0)
                        .cpu()
                        .tolist(),
                        "contact_reference_slip_m_s": number(
                            (sample["slip"] * contact_i).sum() / contact_i.sum().clamp_min(1)
                        ),
                        "foot_contact_slip_m_s": (
                            (sample["slip"] * contact_i).sum(0) / contact_i.sum(0).clamp_min(1)
                        )
                        .cpu()
                        .tolist(),
                        "contact_phase_agreement": number(
                            ((sample["desired_contact"] >= 0.5) == sample["contact"]).float().mean()
                        ),
                        "target_rate_pass": report["target_rate_pass"],
                    }
                    common = {"survived": bool(active[i]), "seconds": args.seconds}
                    metric["stage_failures"] = stage_failures(metric, **common)
                    metric["line_failures"] = (
                        line_failures(
                            metric,
                            progress_m=float(progress[i]),
                            lap_length=SPEC.centerline_length,
                            **common,
                        )
                        if is_line
                        else ["not_line_task"]
                    )
                    per_environment.append(metric)
                report["per_environment"] = per_environment
                report["stage_pass"] = all(not m["stage_failures"] for m in per_environment)
                report["numeric_gate_pass"] = all(not m["line_failures"] for m in per_environment)
                report["accepted"] = False
                report["acceptance_scope"] = (
                    "Single-run numerical evidence only. Final acceptance needs independent "
                    "seeds, observation-noise tests, and actual external-view review."
                )
            report.update(
                {
                    "task": args.task,
                    "checkpoint": args.checkpoint,
                    "seed": args.seed,
                    "num_envs": args.num_envs,
                    "requested_seconds": args.seconds,
                    "survivors": int(active.sum()),
                    "first_episode_seconds": end_time.cpu().tolist(),
                    "first_episode_failures": reasons,
                    "forward_progress_m": progress.cpu().tolist(),
                    "full_laps": (
                        (progress / SPEC.centerline_length).floor().cpu().tolist()
                        if is_line
                        else None
                    ),
                    "overrides": args.override,
                    "observations_corruption": args.observation_noise,
                    "policy_deterministic": True,
                    "camera_trace_directory": str(args.camera_trace_dir)
                    if args.camera_trace_dir else None,
                    "controller": (
                        "untrained_weight_transfer_probe"
                        if args.weight_transfer_probe
                        else "trained_policy"
                        if args.checkpoint
                        else "zero_action"
                    ),
                    "probe_roll_amplitude_rad": args.probe_roll
                    if args.weight_transfer_probe
                    else None,
                    "caveat": "Foot reference speed includes rolling; visual review needed",
                }
            )
            if args.visual_controller_trace:
                report["initial_visual_controller_state"] = initial_controller
                report["visual_controller_parameters"] = controller_config
            if push_term:
                from doublefeet_rl.robustness import impulse_metrics

                report["impulse_transients"] = impulse_metrics(
                    *[h[name].cpu() for name in ("push_count", "push_delta", "tilt",
                                                "speed_error", "yaw_error", "first_active")],
                    env.step_dt,
                )
                report["disturbance_scope"] = "Planar velocity impulses; not fallen get-up"
            if initial_domain is not None:
                report["initial_domain"] = initial_domain
            if force_receipt is not None:
                report['contact_force_diagnostic'] = force_receipt
            if initial_audit is not None:
                report["initial_state_audit"] = initial_audit
            if policy_loading is not None:
                report["policy_loading"] = policy_loading
            if args.camera_capture_pose_trace:
                report["camera_capture_pose_trace"] = {
                    "enabled": True,
                    "source": "Existing camera/renderer caches only; no added sensor update",
                    "clock_scope": "SDK internal clocks, not measured exposure timestamps",
                }
            if args.motion_trace:
                from tools.motion_trace import export_motion_trace

                historical_fields = json.dumps(report, sort_keys=True, allow_nan=False)
                receipt = export_motion_trace(
                    args.motion_trace, h, mask, env.step_dt,
                    {name: report[name] for name in (
                        "task", "checkpoint", "seed", "num_envs", "requested_seconds",
                        "overrides", "observations_corruption", "first_episode_seconds",
                        "first_episode_failures",
                    )},
                )
                assert json.dumps(report, sort_keys=True, allow_nan=False) == historical_fields
                receipt["same_run_historical_report_fields_unchanged"] = True
                report["motion_trace"] = receipt
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            if args.camera_trace_dir:
                (args.camera_trace_dir / "trace.json").write_text(
                    json.dumps({"evaluation": str(args.output), "trace": camera_trace}, indent=2),
                    encoding="utf-8",
                )
            print("EVAL_REPORT", json.dumps(report, indent=2), flush=True)
        finally:
            try:
                if contact_audit is not None:
                    try:
                        if (not args.contact_force_trace.exists()
                                and contact_audit.observer.records['active']):
                            contact_audit.export(args.contact_force_trace,
                                                 status='incomplete_evaluator_error')
                    finally:
                        contact_audit.close()
            finally:
                wrapped.close()


if __name__ == "__main__":
    main()
