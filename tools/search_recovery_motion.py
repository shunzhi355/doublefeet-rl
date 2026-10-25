"""Bounded simulation-only CEM feasibility search; NOT a deployable controller.

Search symmetric hip/knee/arm motion, separately for prone and supine starts.
Every trial begins at a measured settled state, uses unchanged rated motors and
filtered2rad/s targets, and must finish with2s genuinely standing. No teleporting
within a trial. A successful search would only supply a curriculum/demonstration
candidate, still requiring independent impact, feedback and handoff validation.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from tools.train_payload import sha

TIMES = (0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def interpolate_motion(knots, time_s):
    """Four bounded interior knots, zero initial/final stance; outputs physical radians."""
    if knots.shape[-2:] != (4, 3) or not 0 <= time_s <= 16:
        raise ValueError("Expected four hip/knee/arm knots over16seconds")
    if not torch.isfinite(knots).all() or bool((knots.abs() > 1).any()):
        raise ValueError("Normalized search knots must stay in[-1,1]")
    values = torch.cat(
        (torch.zeros_like(knots[..., :1, :]), knots, torch.zeros_like(knots[..., :2, :])), dim=-2
    )
    i = next((i for i in range(6) if time_s <= TIMES[i + 1]), 5)
    fraction = (time_s - TIMES[i]) / (TIMES[i + 1] - TIMES[i])
    short = values[..., i, :] * (1 - fraction) + values[..., i + 1, :] * fraction
    short = short * knots.new_tensor([1.425, 1.425, 1.9])
    targets = knots.new_zeros((*knots.shape[:-2], 10))
    targets[..., 1], targets[..., 5] = short[..., 0], -short[..., 0]
    targets[..., 2], targets[..., 6] = short[..., 1], -short[..., 1]
    targets[..., 8], targets[..., 9] = short[..., 2], -short[..., 2]
    return targets


def cem_update(candidates, scores, mean, std, elite=8):
    if candidates.shape[:2] != scores.shape or not 2 <= elite <= candidates.shape[1]:
        raise ValueError("One score per candidate, at least two elites")
    selected = scores.topk(elite, dim=1).indices
    family = torch.arange(len(mean), device=mean.device)[:, None]
    best = candidates[family, selected]
    return (
        0.3 * mean + 0.7 * best.mean(1),
        (0.3 * std + 0.7 * best.std(1, unbiased=False)).clamp(0.08, 0.7),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poses", type=Path, required=True)
    p.add_argument("--poses-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=20)
    args = p.parse_args()
    if args.output.exists() or not 1 <= args.iterations <= 24:
        p.error("Fresh output and at most24reviewed search iterations required")
    if sha(args.poses) != args.poses_sha256:
        raise ValueError("Measured fallen-pose SHA mismatch")
    data = json.loads(args.poses.read_text())
    count, candidates = len(data["states"]), 48
    if count != 7 or {s["family"] for s in data["states"]} != {"prone", "supine"}:
        raise ValueError("This bounded study requires the reviewed7pose artifact")
    args.output.mkdir(parents=True, exist_ok=False)
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    task, seed = "DoubleFeet-SettledRecovery-v0", 3450
    cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = count * candidates, seed, 17.0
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
            torch.manual_seed(seed)
            n, device = env.num_envs, env.device
            mean = torch.zeros(2, 4, 3, device=device)
            std = torch.full_like(mean, 0.65)
            family_pose = torch.tensor(
                [s["family"] == "supine" for s in data["states"]], device=device, dtype=torch.long
            )
            family = family_pose.repeat(candidates)
            sample_index = torch.arange(candidates, device=device).repeat_interleave(count)
            overall_best = torch.full((2,), -math.inf, device=device)
            best_knots = mean.clone()
            history = []
            for iteration in range(args.iterations):
                wrapped.reset()
                robot = env.scene["robot"]
                action = env.action_manager.get_term("joint_pos")
                ready = env.reward_manager.get_term_cfg("stable")
                population = (
                    mean[:, None] + std[:, None] * torch.randn(2, candidates, 4, 3, device=device)
                ).clamp(-1, 1)
                population[:, 0] = mean
                if iteration:
                    population[:, 1] = best_knots
                knots = population[family, sample_index]
                active = torch.ones(n, dtype=torch.bool, device=device)
                dwell = torch.zeros(n, device=device)
                maximum_dwell, score = dwell.clone(), dwell.clone()
                peak_force, peak_speed, peak_torque = dwell.clone(), dwell.clone(), dwell.clone()
                with torch.inference_mode():
                    for step in range(800):
                        targets = interpolate_motion(knots, step * env.step_dt)
                        obs, reward, terminated, truncated, _ = wrapped.step(
                            (targets - action._offset) / action._scale
                        )
                        active &= ~(terminated | truncated)
                        if (
                            not torch.isfinite(obs["policy"]).all()
                            or not torch.isfinite(reward).all()
                        ):
                            raise RuntimeError("Nonfinite search trajectory")
                        stable = ready.func(env, **ready.params).bool() & active
                        dwell = torch.where(stable, dwell + env.step_dt, 0.0)
                        maximum_dwell = torch.maximum(maximum_dwell, dwell)
                        force = (
                            env.scene["contact_forces"]
                            .data.net_normal_forces_w.torch.norm(dim=-1)
                            .amax(-1)
                        )
                        speed = robot.data.joint_vel.torch.abs().amax(-1)
                        torque = robot.actuators["motors"].applied_effort.abs().amax(-1)
                        peak_force = torch.maximum(peak_force, force * active)
                        peak_speed = torch.maximum(peak_speed, speed * active)
                        peak_torque = torch.maximum(peak_torque, torque * active)
                        if step >= 600:
                            vertical = (-robot.data.projected_gravity_b.torch[:, 2]).clamp(0, 1)
                            height = (
                                robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
                            )
                            score += (
                                active
                                * (
                                    3 * vertical.square()
                                    + 6 * (height / 0.18127).clamp(0, 1) * vertical
                                    + 10 * stable.float()
                                )
                                / 200
                            )
                score += 20 * (dwell >= 2).float() - 10 * (~active).float()
                score -= ((peak_force - 80).clamp_min(0) / 80).clamp_max(10)
                score -= 0.1 * ((peak_speed - 5.236).clamp_min(0) / 5.236).clamp_max(10)
                family_scores = torch.stack(
                    [
                        score.reshape(candidates, count)[:, family_pose == f].mean(1)
                        for f in range(2)
                    ]
                )
                best_scores, indices = family_scores.max(1)
                improved = best_scores > overall_best
                best_knots[improved] = population[torch.arange(2, device=device), indices][improved]
                overall_best = torch.maximum(overall_best, best_scores)
                mean, std = cem_update(population, family_scores, mean, std)
                row = {
                    "iteration": iteration,
                    "passed": int((active & (dwell >= 2)).sum()),
                    "attempts": n,
                    "best_scores": best_scores.cpu().tolist(),
                    "best_knots_prone_supine": best_knots.cpu().tolist(),
                    "peak_contact_N": float(peak_force.max()),
                    "peak_joint_speed_rad_s": float(peak_speed.max()),
                    "peak_torque_Nm": float(peak_torque.max()),
                }
                history.append(row)
                trials = {
                    "population": population.cpu().tolist(),
                    "family_scores": family_scores.cpu().tolist(),
                    "final_standing_dwell_s": dwell.cpu().tolist(),
                    "maximum_standing_dwell_s": maximum_dwell.cpu().tolist(),
                    "active": active.cpu().tolist(),
                    "peak_contact_N": peak_force.cpu().tolist(),
                    "peak_joint_speed_rad_s": peak_speed.cpu().tolist(),
                }
                (args.output / f"iteration_{iteration:02d}.json").write_text(
                    json.dumps(trials), encoding="utf-8"
                )
                print(json.dumps(row), flush=True)
            report = {
                "task": task,
                "seed": seed,
                "source_sha256": sha(__file__),
                "poses_sha256": args.poses_sha256,
                "history": history,
                "best_knots_prone_supine": best_knots.cpu().tolist(),
                "recovery_qualified": False,
                "hardware_qualified": False,
                "scope": "CEM open-loop feasibility ONLY. Trials are not independent evaluations. "
                "No increases to physical ratings. Original strict2second standing gate. "
                "No intra-trial resets counted; sampled extrema censored on failure.",
            }
            (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
