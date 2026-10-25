"""Bounded kinematic-sequence feasibility search, NOT a deployable recovery policy."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from tools.train_payload import sha

PATTERNS = tuple(itertools.product((1.1, 1.4), (0.0, 0.2), (-1.4, 0.0, 1.4)))
CROUCH_PATTERNS = tuple(itertools.product((1.1, 1.4), (-0.8, -1.2, -1.4), (-1.4, 0.0, 1.4)))


def sequence_targets(time_s, pattern, sign, profile="hip_only"):
    """All commands stay within95percentURDF and pass through the unchanged slew filter."""
    h, k, a = pattern
    choices = {"hip_only": PATTERNS, "crouch": CROUCH_PATTERNS}
    if (
        profile not in choices
        or not 0 <= time_s
        or pattern not in choices[profile]
        or sign not in (-1, 1)
    ):
        raise ValueError("Use a reviewed finite sequence and prone/supine sign")
    leg = 0.0 if time_s < 2 else (1.0 if time_s < 5 else max(0.0, (9 - time_s) / 4))
    arm = 1.0 if time_s < 5 else max(0.0, (9 - time_s) / 4)
    knee = arm if profile == "crouch" else leg
    h, k, a = sign * h * leg, sign * k * knee, sign * a * arm
    return [0.0, h, k, 0.0, 0.0, -h, -k, 0.0, a, -a]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poses", type=Path, required=True)
    p.add_argument("--poses-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", choices=("hip_only", "crouch"), default="hip_only")
    args = p.parse_args()
    if args.output.exists() or sha(args.poses) != args.poses_sha256:
        p.error("Require a fresh report and exact checked settled initializations")
    data = json.loads(args.poses.read_text())
    count = len(data["states"])
    patterns = PATTERNS if args.profile == "hip_only" else CROUCH_PATTERNS
    n = count * len(patterns)
    if n > 128:
        raise ValueError("Keep the feasibility search bounded")
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    task = "DoubleFeet-SettledRecovery-v0"
    cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    seed = 3440 if args.profile == "hip_only" else 3441
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = n, seed, 17.0
    cfg.events.reset_base.params.update(
        pose_file=str(args.poses.resolve()),
        pose_sha256=args.poses_sha256,
        standing_probability=0.0,
        cycle_templates=True,
    )
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            robot = env.scene["robot"]
            action = env.action_manager.get_term("joint_pos")
            starts = env.event_manager.get_term_cfg("reset_base").func.template_index.cpu().tolist()
            signs = [1 if data["states"][s]["family"] == "prone" else -1 for s in starts]
            ready = env.reward_manager.get_term_cfg("stable")
            active = torch.ones(n, dtype=torch.bool, device=env.device)
            dwell = torch.zeros(n, device=env.device)
            best, peak_qd, peak_contact = dwell.clone(), dwell.clone(), dwell.clone()
            trace = []
            for step in range(800):
                t = step * env.step_dt
                targets = torch.tensor(
                    [
                        sequence_targets(t, patterns[i // count], signs[i], args.profile)
                        for i in range(n)
                    ],
                    device=env.device,
                )
                obs, reward, terminated, truncated, _ = wrapped.step(
                    (targets - action._offset) / action._scale
                )
                active &= ~(terminated | truncated)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                stable = ready.func(env, **ready.params).bool() & active
                dwell = torch.where(stable, dwell + env.step_dt, 0.0)
                best = torch.maximum(best, dwell)
                peak_qd = torch.maximum(peak_qd, robot.data.joint_vel.torch.abs().amax(-1) * active)
                force = env.scene["contact_forces"].data.net_normal_forces_w.torch
                peak_contact = torch.maximum(peak_contact, force.norm(dim=-1).amax(-1) * active)
                if step % 25 == 0:
                    trace.append(
                        {
                            "t": (step + 1) * env.step_dt,
                            "active": active.cpu().tolist(),
                            "tilt_deg": torch.rad2deg(
                                torch.acos(
                                    (-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)
                                )
                            )
                            .cpu()
                            .tolist(),
                            "root_xyz": (robot.data.root_link_pos_w.torch - env.scene.env_origins)
                            .cpu()
                            .tolist(),
                            "root_quat_xyzw": robot.data.root_link_quat_w.torch.cpu().tolist(),
                            "q": robot.data.joint_pos.torch.cpu().tolist(),
                        }
                    )
            rows = [
                {
                    "index": i,
                    "pattern": list(patterns[i // count]),
                    "pose_index": starts[i],
                    "family": data["states"][starts[i]]["family"],
                    "survived": bool(active[i]),
                    "max_standing_dwell_s": float(best[i]),
                    "final_standing_dwell_s": float(dwell[i]),
                    "peak_joint_speed_rad_s": float(peak_qd[i]),
                    "peak_body_contact_N": float(peak_contact[i]),
                    "standing_dwell_pass": bool(active[i] and dwell[i] >= 2.0),
                }
                for i in range(n)
            ]
            report = {
                "task": task,
                "seed": seed,
                "profile": args.profile,
                "source_sha256": sha(__file__),
                "patterns": patterns,
                "poses_sha256": args.poses_sha256,
                "starts": rows,
                "trace": trace,
                "standing_dwell_passed": sum(r["standing_dwell_pass"] for r in rows),
                "sampling_hz": 50,
                "recovery_qualified": False,
                "hardware_qualified": False,
                "scope": "Open-loop geometry-informed development probe, not learned. "
                "No reset counted. Sampled extrema are censored on failure. "
                "Needs independent dynamic/impact/handoff evaluation.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in report.items() if k not in ("starts", "trace")}))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
