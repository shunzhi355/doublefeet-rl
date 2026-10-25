"""Observer-only Newton physics-step trace. No contact-history reads at500Hz."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path


def trace_summary(trace, foot_ids, dt):
    """First-episode-only sampled extrema, including startup and failing step."""
    import torch

    mask = trace["active"].bool()
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Need nonempty [physics steps,environments] active mask")
    result = {"physics_samples_per_environment": mask.sum(0).tolist()}
    for key in ("normal_force", "joint_velocity", "motor_effort"):
        value = trace[key]
        if value.shape[:2] != mask.shape or not torch.isfinite(value[mask]).all():
            raise ValueError("Invalid or nonfinite trace: " + key)
        selected = value[mask].abs()
        result[key] = {
            "absolute_peak_by_channel": selected.amax(0).tolist(),
            "absolute_p95_by_channel": torch.quantile(selected, 0.95, dim=0).tolist(),
            "absolute_peak": float(selected.max()),
        }
    non_feet = [i for i in range(trace["normal_force"].shape[-1]) if i not in foot_ids]
    result["nonfoot_net_normal_force_peak_N"] = (
        float(trace["normal_force"][mask][:, non_feet].max()) if non_feet else 0.0
    )
    result["sample_period_s"] = dt
    result["physics_steps"] = mask.shape[0]
    result["censored_after_first_termination"] = True
    return result


class PhysicsObserver:
    """Wrap scene.update after native update, never force Sensor.data/history update."""

    def __init__(self, env):
        import torch

        if env._physics_handles_decimation:
            raise ValueError("Cannot claim substep measurements with backend decimation")
        if not math.isclose(env.physics_dt, 0.002) or env.cfg.decimation != 10:
            raise ValueError("This audit is for the pinned500Hz/50Hz contract only")
        self.env = env
        self.original = env.scene.update
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.motor = self.robot.actuators["motors"]
        self.counter = env._sim_step_counter
        self.start_counter = self.counter
        self.active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.records = {k: [] for k in ("normal_force", "joint_velocity", "motor_effort", "active")}
        self.read_only_checks = 0
        self.last_normal = None

    def update(self, dt):
        import torch
        import warp as wp

        result = self.original(dt)
        counter = self.env._sim_step_counter
        if counter == self.counter:
            return result  # reset-related scene updates are not extra physics steps
        if counter != self.counter + 1 or not math.isclose(dt, self.env.physics_dt):
            raise ValueError("Missing or duplicated physics samples")
        self.counter = counter
        check = (counter - self.start_counter) % self.env.cfg.decimation == 0
        # Access owned raw buffers directly, not the data property that refreshes history.
        unchanged = (
            wp.to_torch(self.sensor._data._net_normal_forces_w_history),
            wp.to_torch(self.sensor._timestamp_last_update),
            self.env.action_manager.get_term("joint_pos").processed_actions,
        )
        before = [x.clone() for x in unchanged] if check else []
        view = self.sensor.contact_view
        total = wp.to_torch(view.total_force).reshape(self.env.num_envs, -1, 3)
        friction = wp.to_torch(view.total_force_friction).reshape(self.env.num_envs, -1, 3)
        # Same subtraction as native copy_from_newton_kernel, without updating timers/history.
        self.last_normal = (total - friction).clone()
        self.records["normal_force"].append(self.last_normal.norm(dim=-1))
        self.records["joint_velocity"].append(self.robot.data.joint_vel.torch.clone())
        self.records["motor_effort"].append(self.motor.applied_effort.clone())
        self.records["active"].append(self.active.clone())
        if check:
            for current, old in zip(unchanged, before, strict=True):
                torch.testing.assert_close(current, old, rtol=0, atol=0)
            self.read_only_checks += 1
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3347)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 30 or not 1 <= args.num_envs <= 16:
        parser.error("Bound diagnostic to30seconds and16environments")
    if args.output.exists() or args.output.with_suffix(".pt").exists():
        parser.error("Fresh diagnostic and trace paths required")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.runners import OnPolicyRunner

    import doublefeet_rl.tasks  # noqa: F401
    from tools.train_payload import sha

    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint hash mismatch")
    cfg, agent = resolve_task_config(
        args.task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *args.override]
    )
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    cfg.observations.policy.enable_corruption = True
    cfg.episode_length_s = args.seconds + 1
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        observer = None
        try:
            env = wrapped.unwrapped
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint))
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            observer = PhysicsObserver(env)
            env.scene.update = observer.update
            foot_ids = env.reward_manager.get_term_cfg("support").params["sensor_cfg"].body_ids
            failures = [[] for _ in range(env.num_envs)]
            boundary_error = 0.0
            steps = math.ceil(args.seconds / env.step_dt)
            with torch.inference_mode():
                for _step in range(steps):
                    count = observer.counter
                    obs, reward, done, _ = wrapped.step(policy(obs))
                    assert observer.counter - count == cfg.decimation
                    assert torch.isfinite(reward).all() and torch.isfinite(obs["policy"]).all()
                    alive = observer.active & ~done.bool()
                    # Rewards/terminations already read this sensor at the ordinary50Hz boundary.
                    # Use owned buffer, not data property; exclude auto-reset environments.
                    import warp as wp

                    ordinary = wp.to_torch(observer.sensor._data._net_normal_forces_w)
                    if alive.any():
                        error = (ordinary[alive] - observer.last_normal[alive]).abs().max()
                        boundary_error = max(boundary_error, float(error))
                        torch.testing.assert_close(
                            ordinary[alive], observer.last_normal[alive], atol=1e-6, rtol=1e-6
                        )
                    for index in (observer.active & done.bool()).nonzero().flatten().tolist():
                        failures[index] = [
                            name
                            for name in env.termination_manager.active_terms
                            if env.termination_manager.get_term(name)[index].item()
                        ] or ["unspecified"]
                    observer.active &= ~done.bool()
            trace = {k: torch.stack(v).cpu() for k, v in observer.records.items()}
            assert len(trace["active"]) == steps * cfg.decimation
            report = {
                "task": args.task,
                "seed": args.seed,
                "num_envs": args.num_envs,
                "seconds": args.seconds,
                "overrides": args.override,
                "checkpoint_sha256": sha(args.checkpoint),
                "source_sha256": sha(__file__),
                "survivors": int(observer.active.sum()),
                "first_episode_failures": failures,
                "sensor_names": observer.sensor.sensor_names,
                "foot_sensor_indices_right_left": foot_ids,
                "joint_velocity_names": observer.robot.joint_names,
                "motor_effort_names": observer.motor.joint_names,
                "boundary_force_max_error_N": boundary_error,
                "sensor_history_timestamp_action_unchanged_checks": observer.read_only_checks,
                "summary": trace_summary(trace, foot_ids, env.physics_dt),
                "accepted": False,
                "hardware_qualified": False,
                "scope": "Observer-only500Hz sampled net normal force per body, actual joint "
                "velocity and modeled applied motor effort. Includes startup and first failing "
                "step, excludes later reset episodes. Not individual contact-point force, "
                "continuous-time maxima, calibrated real-servo loads or a delivery qualification. "
                "No extra Sensor.data reads, observation recomputes, reward changes "
                "or action writes.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(trace, args.output.with_suffix(".pt"))
            report["trace_sha256"] = sha(args.output.with_suffix(".pt"))
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report))
        finally:
            if observer is not None:
                env.scene.update = observer.original
            wrapped.close()


if __name__ == "__main__":
    main()
