"""Read-only native reward-versus-post-step gait-clock audit; no physics or reward changes."""

import argparse
import json
from pathlib import Path


def contact_phase_diagnostic(phase, duty, contact, step_dt):
    """Compare phase labels offline only; positive shift means future desired labels.

    This does not re-score any acceptance metric or change the actual gait clock.
    Inputs are post-step samples with the initial second already excluded.
    """
    from doublefeet_rl.gait_math import foot_phase, stance_probability

    if phase.ndim != 2 or duty.shape != phase.shape or contact.shape != (*phase.shape, 2):
        raise ValueError("Expected phase/duty[T,N], contact[T,N,2]")
    labels = contact.reshape(-1, 2).bool()
    p, d = phase.flatten(), duty.flatten()
    scan = []
    for ticks in range(-8, 9):
        desired = stance_probability(foot_phase((p + ticks * step_dt) % 1, d)) >= 0.5
        scan.append(
            {
                "label_shift_seconds": ticks * step_dt,
                "agreement_right_left": (desired == labels).float().mean(0).tolist(),
            }
        )
    raw_feet = (p[:, None] + p.new_tensor([0.0, 0.5])) % 1
    bins = []
    for index in range(20):
        selected = (raw_feet >= index / 20) & (raw_feet < (index + 1) / 20)
        counts = selected.sum(0)
        fractions = (labels & selected).sum(0) / counts.clamp_min(1)
        bins.append(
            {
                "raw_foot_phase_interval": [index / 20, (index + 1) / 20],
                "samples_right_left": counts.tolist(),
                "loaded_fraction_right_left": fractions.tolist(),
            }
        )
    return {
        "offline_label_shift_scan": scan,
        "unshifted_contact_phase_bins": bins,
        "scope": "Diagnostic only, fixed1Hz. No clock, action, physics or gate changes; "
        "do not substitute a shifted agreement for the original acceptance report.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--aligned",
        action="store_true",
        help="Audit opt-in aligned rewards; actor and physical settings unchanged",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Fresh diagnostic artifact required")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
    from doublefeet_rl.reward_timing import forecast_gait
    from doublefeet_rl.tasks.mdp import aligned_rewards, smooth_motion
    from doublefeet_rl.tasks.mdp.rewards import support_cost
    from tools.prepare_robustness import PAYLOAD_SHA
    from tools.train_payload import sha

    assert sha(args.checkpoint) == args.checkpoint_sha256 and sha(args.payload) == PAYLOAD_SHA
    task = "DoubleFeet-MemoryCommandWalk-v5"
    cfg, _ = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=newton_mjwarp",
            "env.commands.base_velocity.ranges.lin_vel_x=[0.06,0.06]",
            "env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]",
            "env.commands.gait.frequency_hz=[1.0,1.0]",
            "env.scene.robot.spawn.usd_path=" + str(args.payload.resolve()),
        ],
    )
    cfg.seed, cfg.scene.num_envs, cfg.episode_length_s = 3294, 8, 7.0
    cfg.observations.policy.enable_corruption = True
    if args.aligned:
        aligned_rewards.configure_aligned_rewards(cfg)
    configured_support = cfg.rewards.support.func
    captured = {}

    def record_unchanged_support(env, sensor_cfg):
        gait = env.command_manager.get_term("gait")
        value = configured_support(env, sensor_cfg)
        _, desired = forecast_gait(
            gait.phase, gait.command, gait.moving, env.step_dt, int(args.aligned)
        )
        captured.update(
            phase=gait.phase.clone(),
            desired=desired.clone(),
            value=value.clone(),
            advance=env.step_dt * gait.command[:, 0] * gait.moving,
        )
        return value  # observational wrapper; no reward or state modification

    cfg.rewards.support.func = record_unchanged_support
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            state = torch.load(args.checkpoint, map_location=env.device, weights_only=False)[
                "actor_state_dict"
            ]
            _validate_mlp(state, 270, 10, True)
            obs, _ = wrapped.reset()
            delta, disagreement, phase_error, examples = [], [], [], []
            sampled_phase, sampled_duty, sampled_contact = [], [], []
            with torch.inference_mode():
                for step in range(300):
                    obs, reward, done, timeout, _ = wrapped.step(mlp_output(state, obs["policy"]))
                    assert not done.any() and not timeout.any(), (
                        "Do not compare clocks across resets"
                    )
                    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                    if step % 25 == 0:
                        for term, old, new in (
                            ("support", support_cost, aligned_rewards.support),
                            (
                                "clearance",
                                smooth_motion.normalized_sole_clearance,
                                aligned_rewards.clearance,
                            ),
                            (
                                "placement",
                                smooth_motion.normalized_placement,
                                aligned_rewards.placement,
                            ),
                        ):
                            params = env.reward_manager.get_term_cfg(term).params
                            torch.testing.assert_close(
                                old(env, **params),
                                new(env, **params, lead_steps=0),
                                atol=1e-7,
                                rtol=1e-6,
                            )
                        params = {
                            k: v
                            for k, v in env.reward_manager.get_term_cfg("clearance").params.items()
                            if k in ("asset_cfg", "offsets", "sizes")
                        }
                        torch.testing.assert_close(
                            smooth_motion.swing_core_clearance(env, **params),
                            aligned_rewards.core_clearance(env, **params, lead_steps=0),
                            atol=1e-7,
                            rtol=1e-6,
                        )
                    gait = env.command_manager.get_term("gait")
                    if (step + 1) * env.step_dt > 1.0:
                        sensor_cfg = env.reward_manager.get_term_cfg("support").params["sensor_cfg"]
                        force = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch
                        sampled_phase.append(gait.phase.clone())
                        sampled_duty.append(gait.command[:, 1].clone())
                        sampled_contact.append(
                            (force[:, sensor_cfg.body_ids].norm(dim=-1) > 0.5).clone()
                        )
                    expected = (captured["phase"] + captured["advance"]) % 1
                    phase_error.append((gait.phase - expected).abs())
                    after = support_cost(
                        env, env.reward_manager.get_term_cfg("support").params["sensor_cfg"]
                    )
                    delta.append((after - captured["value"]).abs())
                    mask = (gait.desired_contact > 0.5) != (captured["desired"] > 0.5)
                    disagreement.append(mask.float())
                    if mask.any() and len(examples) < 8:
                        examples.append(
                            {
                                "step": step,
                                "reward_phase": captured["phase"].cpu().tolist(),
                                "post_step_phase": gait.phase.cpu().tolist(),
                                "reward_support_cost": captured["value"].cpu().tolist(),
                                "post_step_support_cost": after.cpu().tolist(),
                            }
                        )
            report = {
                "task": task,
                "seed": 3294,
                "frames_per_env": 300,
                "num_envs": 8,
                "checkpoint_sha256": args.checkpoint_sha256,
                "payload_sha256": PAYLOAD_SHA,
                "source_sha256": sha(__file__),
                "step_dt_s": env.step_dt,
                "aligned_reward_config": args.aligned,
                "four_legacy_formulas_zero_lead_equivalence_checked": True,
                "post_step_matches_reward_phase_plus_one_step_max_error": float(
                    torch.stack(phase_error).max()
                ),
                "support_cost_absolute_difference_mean": float(torch.stack(delta).mean()),
                "support_cost_absolute_difference_max": float(torch.stack(delta).max()),
                "per_foot_contact_label_disagreement_fraction": float(
                    torch.stack(disagreement).mean()
                ),
                "examples": examples,
                "contact_phase_diagnostic": contact_phase_diagnostic(
                    torch.stack(sampled_phase),
                    torch.stack(sampled_duty),
                    torch.stack(sampled_contact),
                    env.step_dt,
                ),
                "accepted": False,
                "hardware_qualified": False,
                "scope": "Native observational wrapper returns the configured support reward "
                "unchanged. The aligned flag explicitly changes reward phase prediction only. "
                "Compares the same physical post-step state with reward-time versus "
                "evaluator-time gait phase. No resets occur in this audit; no training, "
                "gate modification, or claim of a proven fix.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in report.items() if k != "examples"}))
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
