"""Newton physics-step trace, with an explicit optional startup-command contrast.

Default control is unchanged. The optional neutral prefix is a diagnostic intervention,
not a qualified startup controller. Both modes retain every sample from time zero.
"""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path


def startup_neutral_steps(seconds, step_dt):
    if (isinstance(seconds, bool) or not isinstance(seconds, (float, int))
            or not math.isfinite(seconds) or not 0 <= seconds <= .2
            or isinstance(step_dt, bool) or not isinstance(step_dt, (int, float))
            or not math.isfinite(step_dt) or step_dt <= 0):
        raise ValueError("Neutral diagnostic prefix must be finite and within[0,.2]seconds")
    ticks = seconds / step_dt
    if not math.isclose(ticks, round(ticks), abs_tol=1e-8):
        raise ValueError("Neutral prefix must contain whole policy ticks")
    return round(ticks)


def startup_request(raw, step, neutral_steps):
    """Never mutate network outputs; zero means the existing default joint targets."""
    return raw.new_zeros(raw.shape) if step < neutral_steps else raw


def snapshot_initial_state(env, obs):
    """Read actual postreset state without recomputing observations or drawing RNG."""
    import torch
    import warp as wp

    robot = env.scene["robot"]
    motor = robot.actuators["motors"]
    action = env.action_manager.get_term("joint_pos")
    sensor = env.scene.sensors["contact_forces"]
    protected = [wp.to_torch(sensor._data._net_normal_forces_w_history),
                 wp.to_torch(sensor._timestamp_last_update), action.processed_actions,
                 action.requested_targets, env.action_manager.action, obs["policy"]]
    before = [x.clone() for x in protected]
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(env.device)
    counters = (env.common_step_counter, env._sim_step_counter)
    zero_delay = [0] * env.num_envs
    terms = dict(zip(env.observation_manager.active_terms["policy"],
                     env.observation_manager._group_obs_term_cfgs["policy"], strict=True))
    model = env.sim.physics_manager.get_model()
    solver = env.sim.physics_manager._solver.mjw_model
    domain = {
        "scope": "Actual postreset parameters before first physics step; not policy inputs",
        "body_names": robot.body_names,
        "body_mass_kg": robot.data.body_mass.torch.cpu().tolist(),
        "shape_labels": list(model.shape_label),
        "shape_material_mu": model.shape_material_mu.numpy().tolist(),
        "shape_material_restitution": model.shape_material_restitution.numpy().tolist(),
        "solver_body_mass_kg": solver.body_mass.numpy().tolist(),
        "solver_geom_friction": solver.geom_friction.numpy().tolist(),
        "solver_geom_priority": solver.geom_priority.numpy().tolist(),
        "action_delay_steps": action.transport.delay.cpu().tolist()
        if hasattr(action, "transport") else zero_delay,
        "measurement_delay_steps": {
            name: terms[name].func.buffer.delay.cpu().tolist()
            if hasattr(terms[name].func, "buffer") else zero_delay
            for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
        },
        "motor_joint_names": motor.joint_names,
        "actuator_parameters": {
            name: getattr(motor, name).cpu().tolist()
            for name in ("stiffness", "damping", "motor_effort_limit", "motor_velocity_limit")
        },
    }
    state = {
        "root_xyz_relative": (robot.data.root_link_pos_w.torch
                              - env.scene.env_origins).cpu().tolist(),
        "root_quat_xyzw": robot.data.root_link_quat_w.torch.cpu().tolist(),
        "root_velocity": robot.data.root_vel_w.torch.cpu().tolist(),
        "joint_names": robot.joint_names,
        "joint_pos": robot.data.joint_pos.torch.cpu().tolist(),
        "joint_vel": robot.data.joint_vel.torch.cpu().tolist(),
        "applied_targets": action.processed_actions.cpu().tolist(),
        "requested_targets": action.requested_targets.cpu().tolist(),
        "base_velocity_command": env.command_manager.get_command("base_velocity").cpu().tolist(),
    }
    observation = {"shape": list(obs["policy"].shape),
                   "common_prefix220": obs["policy"][:, :220].cpu().tolist()}
    # Geometry-only startup evidence; do not read ContactSensor.data or advance clocks.
    from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height

    sole = env.reward_manager.get_term_cfg("clearance").params
    state["sole_names_right_left"] = [robot.body_names[i] for i in sole["asset_cfg"].body_ids]
    state["sole_minimum_height_right_left_m"] = sole_minimum_height(
        env, sole["asset_cfg"], sole["offsets"], sole["sizes"]
    ).cpu().tolist()
    json.dumps((domain, state, observation), allow_nan=False)
    for old, new in zip(before, protected, strict=True):
        torch.testing.assert_close(old, new, atol=0, rtol=0)
    assert torch.equal(rng_cpu, torch.get_rng_state())
    assert torch.equal(rng_cuda, torch.cuda.get_rng_state(env.device))
    assert counters == (env.common_step_counter, env._sim_step_counter)
    return domain, state, observation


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
    parser.add_argument("--startup-neutral-seconds", type=float, default=0,
                        help="Diagnostic only: issue zero normalized requests initially, max0.2s")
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
    neutral_steps = startup_neutral_steps(args.startup_neutral_seconds, cfg.sim.dt * cfg.decimation)
    if args.startup_neutral_seconds >= args.seconds:
        parser.error("Observe policy motion after the neutral prefix as well")
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
        observer = None
        try:
            env = wrapped.unwrapped
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            from tools.inference_loading import load_inference_checkpoint

            load_inference_checkpoint(runner, args.checkpoint)
            policy = runner.get_inference_policy(device=env.device)
            obs, _ = wrapped.reset()
            initial_domain, initial_state, initial_observation = snapshot_initial_state(env, obs)
            observer = PhysicsObserver(env)
            env.scene.update = observer.update
            foot_ids = env.reward_manager.get_term_cfg("support").params["sensor_cfg"].body_ids
            failures = [[] for _ in range(env.num_envs)]
            boundary_error = 0.0
            steps = math.ceil(args.seconds / env.step_dt)
            startup_commands = []
            with torch.inference_mode():
                for _step in range(steps):
                    count = observer.counter
                    raw = policy(obs)
                    issued = startup_request(raw, _step, neutral_steps)
                    if _step < 10:
                        startup_commands.append({"step": _step, "time_s": _step * env.step_dt,
                                                 "raw": raw.cpu().tolist(),
                                                 "issued": issued.cpu().tolist()})
                    obs, reward, done, _ = wrapped.step(issued)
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
                "observations_corruption": True,
                "policy_deterministic": True,
                "startup_neutral_seconds": args.startup_neutral_seconds,
                "startup_neutral_policy_ticks": neutral_steps,
                "startup_commands_first10_policy_ticks": startup_commands,
                "initial_domain": initial_domain,
                "initial_state": initial_state,
                "initial_observation": initial_observation,
                "initial_snapshot_preserves_rng_counters_history_actions_observation": True,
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
                "scope": "500Hz sampled net normal force per body, actual joint "
                "velocity and modeled applied motor effort. Includes startup and first failing "
                "step, excludes later reset episodes. Not individual contact-point force, "
                "continuous-time maxima, calibrated real-servo loads or a delivery qualification. "
                "No extra Sensor.data reads, observation recomputes, reward changes "
                "or observer action writes. Nonzero startup_neutral_seconds explicitly changes "
                "issued requests only during the recorded initial prefix; no pose reset, "
                "hidden settling period, clock freeze or deleted startup samples.",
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
