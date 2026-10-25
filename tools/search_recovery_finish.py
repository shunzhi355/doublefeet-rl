"""Simulation-only recovery01-to-standing search. No resets or pose edits during a trial.

The old recovery policy sometimes reaches a low upright crouch, but neutral
handoff collapses. Search a bounded joint-target transition from that actually
reached state. Gravity-triggered switching uses simulator truth for diagnosis,
not a certified IMU controller. A search hit is not independent qualification.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from tools.search_recovery_motion import cem_update
from tools.train_payload import sha


def finish_targets(knots, initial, elapsed):
    """Three normalized ten-joint knots at1,3,5s, neutral from8s onward."""
    if knots.shape[-2:] != (3, 10) or initial.shape != knots.shape[:-2] + (10,):
        raise ValueError("Expected three full-joint knots and one initial target")
    if elapsed.shape != initial.shape[:-1] or not torch.isfinite(knots).all():
        raise ValueError("Finite knots and one elapsed time per trial required")
    if (knots.abs() > 1).any():
        raise ValueError("Search cannot expand action limits")
    times = (0.0, 1.0, 3.0, 5.0, 8.0)
    values = torch.cat((initial[:, None], knots, torch.zeros_like(initial[:, None])), 1)
    out = torch.zeros_like(initial)
    for i in range(4):
        fraction = ((elapsed - times[i]) / (times[i + 1] - times[i])).clamp(0, 1)
        value = values[:, i] * (1 - fraction[:, None]) + values[:, i + 1] * fraction[:, None]
        mask = (elapsed >= times[i]) & (elapsed < times[i + 1])
        out = torch.where(mask[:, None], value, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--poses-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.iterations <= 20:
        parser.error("Fresh output, at most20 reviewed search iterations")
    if sha(args.checkpoint) != args.checkpoint_sha256 or sha(args.poses) != args.poses_sha256:
        raise ValueError("Input hash mismatch")
    data = json.loads(args.poses.read_text())
    if len(data["states"]) != 7:
        raise ValueError("Requires reviewed seven-state initialization")
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
    from doublefeet_rl.parameters import JOINT_NAMES

    task, seed, count, population_size = "DoubleFeet-SettledRecovery-v0", 3451, 7, 32
    cfg, _ = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = (population_size + 2) * count, seed, 21.0
    cfg.observations.policy.enable_corruption = True
    cfg.events.physics_material.params["static_friction_range"] = (0.95, 0.95)
    cfg.events.reset_base.params.update(
        pose_file=str(args.poses.resolve()),
        pose_sha256=args.poses_sha256,
        standing_probability=0.0,
        cycle_templates=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            device = env.device
            state = torch.load(args.checkpoint, map_location=device, weights_only=False)[
                "actor_state_dict"
            ]
            _validate_mlp(state, 220, 10, True)
            robot = env.scene["robot"]
            ids, order = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
            action = env.action_manager.get_term("joint_pos")
            ready = env.reward_manager.get_term_cfg("stable")
            n = env.num_envs
            sample = torch.arange(population_size + 2, device=device).repeat_interleave(count)
            family_pose = torch.tensor(
                [s["family"] == "supine" for s in data["states"]], device=device, dtype=torch.long
            )
            family = family_pose.repeat(population_size + 2)
            mean = torch.zeros(2, 3, 10, device=device)
            std = torch.full_like(mean, 0.4)
            generator = torch.Generator(device=device).manual_seed(seed)
            history = []
            for iteration in range(args.iterations):
                obs, _ = wrapped.reset()
                population = (
                    mean[:, None]
                    + std[:, None]
                    * torch.randn(2, population_size, 3, 10, generator=generator, device=device)
                ).clamp(-1, 1)
                population[:, 0] = mean
                knots = population[family, (sample - 2).clamp_min(0)]
                active = torch.ones(n, dtype=torch.bool, device=device)
                switched = torch.zeros_like(active)
                dwell = torch.zeros(n, device=device)
                upright_dwell, elapsed, score, best_dwell = [dwell.clone() for _ in range(4)]
                peak_force, peak_speed, peak_torque, max_height = [dwell.clone() for _ in range(4)]
                initial = torch.zeros(n, 10, device=device)
                trace = []
                with torch.inference_mode():
                    for step in range(1000):
                        upright = -robot.data.projected_gravity_b.torch[:, 2] > math.cos(
                            math.radians(15)
                        )
                        upright_dwell = torch.where(
                            upright & active, upright_dwell + env.step_dt, 0.0
                        )
                        new = (upright_dwell >= 0.2) & ~switched & active & (sample != 0)
                        initial[new] = (
                            (action.processed_actions - action._offset) / action._scale
                        )[new]
                        switched |= new
                        policy = mlp_output(state, obs["policy"])
                        requested = finish_targets(knots, initial, elapsed)
                        requested[sample == 1] = 0.0  # paired neutral-transition control
                        raw = torch.where(switched[:, None], requested, policy)
                        obs, reward, terminated, truncated, _ = wrapped.step(raw)
                        active &= ~(terminated | truncated)
                        elapsed += switched * env.step_dt
                        if (
                            not torch.isfinite(obs["policy"]).all()
                            or not torch.isfinite(reward).all()
                        ):
                            raise RuntimeError("Nonfinite recovery-finish search")
                        stable = ready.func(env, **ready.params).bool() & active
                        dwell = torch.where(stable, dwell + env.step_dt, 0.0)
                        best_dwell = torch.maximum(best_dwell, dwell)
                        vertical = (-robot.data.projected_gravity_b.torch[:, 2]).clamp(0, 1)
                        height = (
                            robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
                        )
                        max_height = torch.maximum(max_height, height * active)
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
                        if step >= 750:
                            score += (
                                active
                                * (
                                    3 * vertical.square()
                                    + 6 * (height / 0.18127).clamp(0, 1) * vertical
                                    + 10 * stable.float()
                                )
                                / 250
                            )
                        if step % 25 == 0:
                            trace.append(
                                torch.cat(
                                    (
                                        height[:, None],
                                        vertical[:, None],
                                        robot.data.joint_pos.torch[:, ids],
                                    ),
                                    -1,
                                ).cpu()
                            )
                score += 20 * (dwell >= 2).float() - 10 * (~active).float()
                score -= ((peak_force - 80).clamp_min(0) / 80).clamp_max(10)
                score -= 0.1 * ((peak_speed - 5.236).clamp_min(0) / 5.236).clamp_max(10)
                scores = torch.stack(
                    [
                        score.reshape(population_size + 2, count)[2:, family_pose == f].mean(1)
                        for f in range(2)
                    ]
                )
                best_scores, indices = scores.max(1)
                best_knots = population[torch.arange(2, device=device), indices]
                mean, std = cem_update(population, scores, mean, std)
                passed = active & (dwell >= 2)
                row = {
                    "iteration": iteration,
                    "passed": int(passed[sample >= 2].sum()),
                    "attempts": population_size * count,
                    "policy_control_passed": int(passed[sample == 0].sum()),
                    "neutral_control_passed": int(passed[sample == 1].sum()),
                    "switched_search_starts": int(switched[sample >= 2].sum()),
                    "best_scores": best_scores.cpu().tolist(),
                    "max_height_m": float(max_height.max()),
                    "maximum_standing_dwell_s": float(best_dwell.max()),
                    "peak_contact_N": float(peak_force.max()),
                    "peak_joint_speed_rad_s": float(peak_speed.max()),
                    "peak_torque_Nm": float(peak_torque.max()),
                    "best_knots": best_knots.cpu().tolist(),
                }
                history.append(row)
                best_trials = torch.stack(
                    [
                        (indices[f] + 2) * count + (family_pose == f).nonzero()[0, 0]
                        for f in range(2)
                    ]
                ).cpu()
                trials = {
                    "population": population.cpu().tolist(),
                    "family_scores": scores.cpu().tolist(),
                    "final_standing_dwell_s": dwell.cpu().tolist(),
                    "maximum_standing_dwell_s": best_dwell.cpu().tolist(),
                    "active": active.cpu().tolist(),
                    "switched": switched.cpu().tolist(),
                    "peak_contact_N": peak_force.cpu().tolist(),
                    "peak_joint_speed_rad_s": peak_speed.cpu().tolist(),
                    "best_example_trace": torch.stack(trace)[:, best_trials].tolist(),
                    "trace_columns": ["height_m", "upright_cosine", *order],
                    "trace_dt_s": 0.5,
                }
                (args.output / f"iteration_{iteration:02d}.json").write_text(
                    json.dumps(trials), encoding="utf-8"
                )
                print(json.dumps(row), flush=True)
            report = {
                "task": task,
                "seed": seed,
                "source_sha256": sha(__file__),
                "checkpoint_sha256": args.checkpoint_sha256,
                "poses_sha256": args.poses_sha256,
                "history": history,
                "friction": 0.95,
                "recovery_qualified": False,
                "hardware_qualified": False,
                "scope": "Feedback bootstrap then open-loop bounded finish search; "
                "privileged gravity trigger only for feasibility. "
                "No intra-trial resets/pose edits. "
                "Original strict2s standing gate, motor ratings and2rad/s slew. "
                "Search trials are not independent acceptance; failure-step extrema censored. "
                "One policy-only and one neutral-transition control per each of7initial poses, "
                "every iteration.",
            }
            (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
