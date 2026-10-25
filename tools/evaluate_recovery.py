"""First-episode fallen recovery diagnostic. No reset counts as recovery or handoff."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path

from tools.train_payload import sha


def valid_recovery_window(seconds, num_envs, home_transition, contact_audit):
    if contact_audit:
        return home_transition and num_envs == 28 and 1 <= seconds <= 3
    return 12 <= seconds <= 30 and 7 <= num_envs <= 64


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--poses", type=Path, required=True)
    p.add_argument("--poses-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3421)
    p.add_argument("--num-envs", type=int, default=28)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument(
        "--contact-audit",
        action="store_true",
        help="Short1..3s28-start observer replay; record existing contact buffers at transitions",
    )
    p.add_argument(
        "--home-transition",
        action="store_true",
        help="Development-only: after0.2s below15deg tilt, request filtered neutral",
    )
    p.add_argument(
        "--task",
        default="DoubleFeet-SettledRecovery-v0",
        choices=("DoubleFeet-SettledRecovery-v0", "DoubleFeet-SettledRecovery-v1"),
    )
    args = p.parse_args()
    if args.output.exists() or not valid_recovery_window(
        args.seconds, args.num_envs, args.home_transition, args.contact_audit
    ):
        p.error(
            "Fresh12..30s7..64-start report; contact audit requires home-transition,28starts,1..3s"
        )
    if sha(args.checkpoint) != args.checkpoint_sha256 or sha(args.poses) != args.poses_sha256:
        raise ValueError("Recovery checkpoint/initialization SHA mismatch")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import JOINT_NAMES

    task = args.task
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    cfg.episode_length_s = args.seconds + 1
    cfg.observations.policy.enable_corruption = True
    cfg.events.reset_base.params.update(
        pose_file=str(args.poses.resolve()),
        pose_sha256=args.poses_sha256,
        standing_probability=0.0,
        cycle_templates=True,
    )
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            env = wrapped.unwrapped
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint))
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            robot = env.scene["robot"]
            joint_ids, joint_order = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
            action = env.action_manager.get_term("joint_pos")
            ready = env.reward_manager.get_term_cfg("stable")
            starts = env.event_manager.get_term_cfg("reset_base").func.template_index.cpu().tolist()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
            dwell = torch.zeros(args.num_envs, device=env.device)
            best, max_height = dwell.clone(), dwell.clone()
            min_tilt = torch.full_like(dwell, math.pi)
            peak_qd, peak_contact, peak_torque = dwell.clone(), dwell.clone(), dwell.clone()
            raw_clip, max_rate, trace = dwell.clone(), dwell.clone(), []
            previous = action.processed_actions.clone()
            upright_dwell = dwell.clone()
            home = torch.zeros_like(active)
            switch_states = []

            def snapshot(i, time_s):
                result = {
                    "index": i,
                    "time_s": time_s,
                    "pose_index": starts[i],
                    "position": (robot.data.root_link_pos_w.torch[i] - env.scene.env_origins[i])
                    .cpu()
                    .tolist(),
                    "quat_xyzw": robot.data.root_link_quat_w.torch[i].cpu().tolist(),
                    "joint_position": robot.data.joint_pos.torch[i, joint_ids].cpu().tolist(),
                    "joint_velocity": robot.data.joint_vel.torch[i, joint_ids].cpu().tolist(),
                    "base_velocity": robot.data.root_vel_w.torch[i].cpu().tolist(),
                    "gravity_body": robot.data.projected_gravity_b.torch[i].cpu().tolist(),
                }
                if args.contact_audit:
                    import warp as wp

                    sensor = env.scene["contact_forces"]
                    history = wp.to_torch(sensor._data._net_normal_forces_w_history)
                    old_history = history.clone()
                    # Owned buffers already refreshed by ordinary rewards/terminations;
                    # deliberately avoid Sensor.data, which can advance contact history.
                    normal = wp.to_torch(sensor._data._net_normal_forces_w)
                    result.update(
                        contact_sensor_names=sensor.sensor_names,
                        normal_forces_w=normal[i].cpu().tolist(),
                        applied_joint_targets=action.processed_actions[i].cpu().tolist(),
                        body_names=robot.body_names,
                        body_link_position=(
                            robot.data.body_link_pos_w.torch[i] - env.scene.env_origins[i]
                        )
                        .cpu()
                        .tolist(),
                        body_link_quat_xyzw=robot.data.body_link_quat_w.torch[i].cpu().tolist(),
                        body_com_position=(
                            robot.data.body_com_pos_w.torch[i] - env.scene.env_origins[i]
                        )
                        .cpu()
                        .tolist(),
                        body_masses_kg=robot.data.body_mass.torch[i].cpu().tolist(),
                    )
                    torch.testing.assert_close(history, old_history, atol=0, rtol=0)
                    result["contact_history_unchanged"] = True
                return result

            with torch.inference_mode():
                for step in range(math.ceil(args.seconds / env.step_dt)):
                    raw = policy(obs)
                    raw_clip += (raw.abs() > 1).float().mean(-1) * active
                    if args.home_transition:
                        upright = -robot.data.projected_gravity_b.torch[:, 2] > math.cos(
                            math.radians(15)
                        )
                        upright_dwell = torch.where(
                            upright & active, upright_dwell + env.step_dt, 0.0
                        )
                        new_home = (upright_dwell >= 0.2) & ~home & active
                        for i in new_home.nonzero().flatten().cpu().tolist():
                            switch_states.append(snapshot(i, step * env.step_dt))
                        home |= new_home
                        raw = torch.where(home[:, None], torch.zeros_like(raw), raw)
                    obs, reward, dones, _ = wrapped.step(raw)
                    active &= ~dones.bool()
                    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(reward).all():
                        raise RuntimeError("Nonfinite recovery trajectory")
                    stable = ready.func(env, **ready.params).bool() & active
                    dwell = torch.where(stable, dwell + env.step_dt, 0.0)
                    best = torch.maximum(best, dwell)
                    tilt = torch.acos((-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1))
                    height = robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
                    min_tilt = torch.minimum(min_tilt, torch.where(active, tilt, math.pi))
                    max_height = torch.maximum(max_height, height * active)
                    speed = robot.data.joint_vel.torch.abs().amax(-1)
                    contact = env.scene["contact_forces"].data.net_normal_forces_w.torch
                    force = contact.norm(dim=-1).amax(-1)
                    torque = robot.actuators["motors"].applied_effort.abs().amax(-1)
                    rate = (action.processed_actions - previous).abs().amax(-1) / env.step_dt
                    peak_qd = torch.maximum(peak_qd, speed * active)
                    peak_contact = torch.maximum(peak_contact, force * active)
                    peak_torque = torch.maximum(peak_torque, torque * active)
                    max_rate = torch.maximum(max_rate, rate * active)
                    previous.copy_(action.processed_actions)
                    if step % 25 == 0:
                        trace.append(
                            {
                                "t": (step + 1) * env.step_dt,
                                "tilt_deg": torch.rad2deg(tilt).cpu().tolist(),
                                "height_m": height.cpu().tolist(),
                                "active": active.cpu().tolist(),
                                "q": robot.data.joint_pos.torch[:, joint_ids].cpu().tolist(),
                            }
                        )
            rows = []
            for i in range(args.num_envs):
                rows.append(
                    {
                        "index": i,
                        "pose_index": starts[i],
                        "first_episode_active": bool(active[i]),
                        "max_stable_dwell_s": float(best[i]),
                        "final_stable_dwell_s": float(dwell[i]),
                        "minimum_tilt_deg": float(torch.rad2deg(min_tilt[i])),
                        "max_height_m": float(max_height[i]),
                        "peak_joint_speed_rad_s": float(peak_qd[i]),
                        "peak_body_contact_N": float(peak_contact[i]),
                        "peak_torque_Nm": float(peak_torque[i]),
                        "max_target_rate_rad_s": float(max_rate[i]),
                        "raw_clip_fraction": float(raw_clip[i] / (step + 1)),
                        "standing_dwell_pass": bool(active[i] and dwell[i] >= 2.0),
                        "home_requested": bool(home[i]),
                    }
                )
            report = {
                "task": task,
                "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": args.checkpoint_sha256,
                "poses_sha256": args.poses_sha256,
                "seed": args.seed,
                "seconds": args.seconds,
                "starts": rows,
                "trace": trace,
                "joint_order": joint_order,
                "home_transition_diagnostic": args.home_transition,
                "short_contact_audit": args.contact_audit,
                "home_transition_semantics": (
                    "If enabled: simulator gravity trigger only, not a deployment controller. "
                    "Original rated motors, joint bounds and target slew are preserved. "
                    "No root/joint reset. Raw clipping measures unmodified learned-policy "
                    "proposals even after switching."
                ),
                "switch_states": switch_states,
                "final_states": [snapshot(i, args.seconds) for i in range(args.num_envs)],
                "standing_dwell_passed": sum(r["standing_dwell_pass"] for r in rows),
                "observation_noise": True,
                "deterministic": True,
                "sampling_hz": 1 / env.step_dt,
                "handoff_tested": False,
                "recovery_qualified": False,
                "hardware_qualified": False,
                "scope": "Prone/supine settled starts only; no mid-episode resets counted. "
                "Standing dwell alone does not qualify recovery without impact, "
                "external-view and safe locomotion handoff review.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in report.items() if k not in ("starts", "trace")}))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
