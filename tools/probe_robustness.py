"""Read native solver contacts, mass, actuator tensors and applied impulse before training."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def friction_probe_range(mu, interval=None):
    values = (mu, mu) if interval is None else tuple(interval)
    if (
        len(values) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
            for v in values
        )
        or not 0.3 <= values[0] <= values[1] <= 1.5
    ):
        raise ValueError("Use finite ordered probe friction bounds in[.3,1.5]")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=(
            "DoubleFeet-RobustWalk-v3",
            "DoubleFeet-RobustLineFollow-v3",
            "DoubleFeet-BarrierWalk-v4",
            "DoubleFeet-MemoryBarrierWalk-v5",
            "DoubleFeet-AlignedMemoryWalk-v6",
            "DoubleFeet-SupportYawMemoryWalk-v7",
            "DoubleFeet-SupportYaw15MemoryWalk-v8",
            "DoubleFeet-YawChangeMemoryWalk-v9",
            "DoubleFeet-SoftLandingMemoryWalk-v10",
            "DoubleFeet-InertiaMixtureMemoryWalk-v11",
            "DoubleFeet-CycleDriftMemoryWalk-v12",
            "DoubleFeet-CycleStateMemoryWalk-v13",
            "DoubleFeet-PrivilegedMemoryWalk-v14",
            "DoubleFeet-LongMemoryPrivilegedWalk-v15",
            "DoubleFeet-MemoryRobustWalk-v5",
            "DoubleFeet-MemoryRobustLineFollow-v5",
        ),
        required=True,
    )
    material = parser.add_mutually_exclusive_group()
    material.add_argument("--mu", type=float, default=0.6)
    material.add_argument(
        "--mu-range",
        type=float,
        nargs=2,
        help="Audit sampled material range as well as native contact values",
    )
    parser.add_argument(
        "--mu-split",
        type=float,
        help="Opt-in balanced mixed-env friction bands; requires --mu-range",
    )
    parser.add_argument("--nominal-fraction", type=float, default=0.0)
    parser.add_argument("--num-envs", type=int, choices=(8, 512), default=8)
    lag = parser.add_mutually_exclusive_group()
    lag.add_argument("--imu-action-lag-focus", action="store_true")
    lag.add_argument(
        "--upper-mu-lag-focus",
        action="store_true",
        help="Joint action/IMUlag in half the upper endpoint-curriculum band only",
    )
    parser.add_argument(
        "--endpoint-lag-rehearsal",
        action="store_true",
        help="Add one third of low endpoint IDs to the upper-band lag curriculum",
    )
    parser.add_argument("--mu-endpoint-focus", action="store_true")
    parser.add_argument(
        "--upper-gyro-lag-focus",
        action="store_true",
        help="Gyro-only lag on the complementary96upper IDs, all else unchanged",
    )
    parser.add_argument(
        "--upper-gyro-lag-half-focus",
        action="store_true",
        help="Limit extra gyro-only focus to48 IDs; restore other48 original draws",
    )
    parser.add_argument(
        "--upper-gyro-lag-three-quarter-focus",
        action="store_true",
        help="Select72 complementary gyro IDs; retain24 independent draws",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--usd-sha256")
    parser.add_argument("--payload-metadata", type=Path)
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--distribution-metadata-directory", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output")
    if bool(args.distribution_metadata_directory) != (
        args.task in (
            "DoubleFeet-InertiaMixtureMemoryWalk-v11", "DoubleFeet-CycleDriftMemoryWalk-v12",
            "DoubleFeet-CycleStateMemoryWalk-v13",
            "DoubleFeet-PrivilegedMemoryWalk-v14",
            "DoubleFeet-LongMemoryPrivilegedWalk-v15",
        )
    ):
        parser.error("The opt-in mixture task requires its three reviewed metadata files")
    payload_metadata = None
    if any((args.usd, args.usd_sha256, args.payload_metadata, args.metadata_sha256)):
        from tools.train_payload import sha

        assert all((args.usd, args.usd_sha256, args.payload_metadata, args.metadata_sha256))
        assert sha(args.usd) == args.usd_sha256
        assert sha(args.payload_metadata) == args.metadata_sha256
        payload_metadata = json.loads(args.payload_metadata.read_text())
        assert payload_metadata["payload_sha256"] == args.usd_sha256
    try:
        low_mu, high_mu = friction_probe_range(args.mu, args.mu_range)
    except ValueError as exc:
        parser.error(str(exc))
    requested_mu = args.mu if args.mu_range is None else None
    if args.mu_split is not None and (
        args.mu_range is None
        or not math.isfinite(args.mu_split)
        or not low_mu < args.mu_split < high_mu
    ):
        parser.error("Use --mu-range with a finite strictly interior --mu-split")
    if args.mu_endpoint_focus and (args.mu_split is None or args.imu_action_lag_focus):
        parser.error("Endpoint focus requires split bands, not the legacy mixed-wide lag focus")
    if args.upper_mu_lag_focus and (
        not args.mu_endpoint_focus or args.mu_split != 0.8 or (low_mu, high_mu) != (0.65, 1.1)
    ):
        parser.error("Upper-only lag requires the reviewed full-range endpoint curriculum")
    lag_enabled = args.imu_action_lag_focus or args.upper_mu_lag_focus
    if args.endpoint_lag_rehearsal and not args.upper_mu_lag_focus:
        parser.error("Endpoint lag rehearsal requires the reviewed upper-only base focus")
    if args.upper_gyro_lag_focus and not args.endpoint_lag_rehearsal:
        parser.error("Upper gyro focus requires the endpoint-lag base curriculum")
    if args.upper_gyro_lag_half_focus and (
        not args.upper_gyro_lag_focus or args.num_envs != 512 or args.nominal_fraction != 0.25
    ):
        parser.error("Half gyro focus requires the reviewed512env gyro-focus base")
    if args.upper_gyro_lag_three_quarter_focus and (
        args.upper_gyro_lag_half_focus
        or not args.upper_gyro_lag_focus
        or args.num_envs != 512
        or args.nominal_fraction != 0.25
    ):
        parser.error("Three-quarter focus requires exclusive reviewed512env gyro-focus base")

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    cfg, _ = resolve_task_config(
        args.task,
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=newton_mjwarp",
            f"env.events.physics_material.params.static_friction_range=[{low_mu},{high_mu}]",
            *(["env.scene.robot.spawn.usd_path=" + str(args.usd.resolve())] if args.usd else []),
            *(
                [
                    "env.events.payload_distribution.params.metadata_directory="
                    + str(args.distribution_metadata_directory.resolve())
                ]
                if args.distribution_metadata_directory
                else []
            ),
        ],
    )
    count_envs = args.num_envs
    cfg.scene.num_envs = count_envs
    cfg.nominal_fraction = args.nominal_fraction
    cfg.imu_action_lag_focus = lag_enabled
    cfg.imu_action_lag_upper_only = args.upper_mu_lag_focus
    cfg.endpoint_imu_action_lag_focus = args.endpoint_lag_rehearsal
    cfg.upper_gyro_lag_focus = args.upper_gyro_lag_focus
    cfg.upper_gyro_lag_half_focus = args.upper_gyro_lag_half_focus
    cfg.upper_gyro_lag_three_quarter_focus = args.upper_gyro_lag_three_quarter_focus
    cfg.events.physics_material.params["stratify_at"] = args.mu_split
    cfg.events.physics_material.params["endpoint_focus"] = args.mu_endpoint_focus
    cfg.seed = 3290
    if args.task in ("DoubleFeet-CycleDriftMemoryWalk-v12", "DoubleFeet-CycleStateMemoryWalk-v13",
                     "DoubleFeet-PrivilegedMemoryWalk-v14",
                     "DoubleFeet-LongMemoryPrivilegedWalk-v15"):
        cfg.commands.gait.frequency_hz = (1., 1.)
    cfg.episode_length_s = 20
    cfg.validate()
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(args.task, cfg=cfg)
        try:
            env = wrapped.unwrapped
            obs, _ = wrapped.reset()
            actor_width = (2700 if args.task == 'DoubleFeet-LongMemoryPrivilegedWalk-v15'
                           else 270 if 'Memory' in args.task else 220)
            assert obs["policy"].shape == (count_envs, actor_width)
            critic_width = {"DoubleFeet-CycleStateMemoryWalk-v13": 98,
                            "DoubleFeet-PrivilegedMemoryWalk-v14": 208,
                            "DoubleFeet-LongMemoryPrivilegedWalk-v15": 208}.get(args.task, 47)
            assert obs["critic"].shape == (count_envs, critic_width)
            robot = env.scene["robot"]
            motor = robot.actuators["motors"]
            gains = {}
            for name, base, bounds in (
                ("stiffness", 8, (0.9, 1.1)),
                ("damping", 0.15, (0.9, 1.1)),
                ("motor_effort_limit", 1.6671305, (0.85, 1)),
                ("motor_velocity_limit", 5.23598775598, (0.85, 1)),
            ):
                values = getattr(motor, name).detach().cpu().numpy()
                gains[name] = {"min": float(values.min()), "max": float(values.max())}
                assert values.min() >= base * bounds[0] - 1e-5
                assert values.max() <= base * bounds[1] + 1e-5
            base_id = robot.body_names.index("base_link")
            masses = robot.data.body_mass.torch[:, base_id].cpu().tolist()
            assert all(1.19723 <= v <= 1.39724 for v in masses), masses
            first_runtime = []
            original_update = env.scene.update
            start_counter = env._sim_step_counter
            properties_by_world = None
            mixture = None
            if args.distribution_metadata_directory:
                from tools.batched_payload_properties import read_batched_properties

                assert payload_metadata is not None
                mixture = env.event_manager.get_term_cfg("payload_distribution").func
                properties_by_world = [
                    mixture.specs[i]["bodies_after"] for i in mixture.case_index.cpu().tolist()
                ]

                def update(dt):
                    value = original_update(dt)
                    if env._sim_step_counter != start_counter and not first_runtime:
                        assert env._sim_step_counter == start_counter + 1
                        first_runtime.append(
                            read_batched_properties(
                                env, payload_metadata, properties_by_world=properties_by_world
                            )
                        )
                    return value

                env.scene.update = update
            for _ in range(25):
                obs, _, _, _, _ = wrapped.step(torch.zeros(count_envs, 10, device=env.device))
                assert torch.isfinite(obs["policy"]).all()
            env.scene.update = original_update
            solver = env.sim.physics_manager._solver
            data = solver.mjw_data
            solver_masses = solver.mjw_model.body_mass.numpy()
            public_masses = robot.data.body_mass.torch.cpu().numpy()
            assert solver_masses.shape == (count_envs, 12), solver_masses.shape
            mass_solver_pass = bool(
                np.allclose(
                    np.sort(solver_masses[:, 1:], axis=1), np.sort(public_masses, axis=1), atol=1e-6
                )
            )
            assert mass_solver_pass, (solver_masses, public_masses)
            count = int(data.nacon.numpy()[0])
            assert count > 0
            friction = data.contact.friction.numpy()[:count]
            cohort = env._robust_nominal_cohort.cpu().numpy()
            world_ids = data.contact.worldid.numpy()[:count]
            material_term = env.event_manager.get_term_cfg("physics_material").func
            sampled_mu = material_term.sampled_mu.detach().cpu().numpy()
            assert np.isfinite(sampled_mu).all() and sampled_mu.shape == (count_envs,)
            assert np.all(sampled_mu[~cohort] >= low_mu - 1e-6)
            assert np.all(sampled_mu[~cohort] <= high_mu + 1e-6)
            assert np.allclose(sampled_mu[cohort], 1.0, atol=1e-6)
            lower = None
            if args.mu_split is not None:
                lower = material_term.lower_mu_cohort.detach().cpu().numpy()
                expected_lower = np.zeros(count_envs, dtype=bool)
                mixed_ids = np.flatnonzero(~cohort)
                expected_lower[mixed_ids[: len(mixed_ids) // 2]] = True
                assert np.array_equal(lower, expected_lower) and not np.any(lower & cohort)
                assert np.all(sampled_mu[lower] <= args.mu_split + 1e-6)
                assert np.all(sampled_mu[~lower & ~cohort] >= args.mu_split - 1e-6)
                # Every band, including the nominal cohort, has real native contacts.
                assert set(world_ids.tolist()) == set(range(count_envs))
            else:
                assert material_term.lower_mu_cohort is None
            endpoint = None
            if args.mu_endpoint_focus:
                endpoint = material_term.endpoint_mu_cohort.cpu().numpy()
                low_ids = np.flatnonzero(lower)
                expected_endpoint = np.zeros(count_envs, dtype=bool)
                expected_endpoint[low_ids[::2][: len(low_ids) // 2]] = True
                assert np.array_equal(endpoint, expected_endpoint)
                assert np.allclose(sampled_mu[endpoint], low_mu, atol=1e-7)
                if count_envs == 512 and args.nominal_fraction == 0.25:
                    assert endpoint.sum() == 96
            else:
                assert material_term.endpoint_mu_cohort is None
                assert material_term.pre_endpoint_mu is None
            expected_mu = sampled_mu[world_ids]
            material_pass = bool(np.allclose(friction[:, :2], expected_mu[:, None], atol=1e-6))
            if not material_pass:
                model = env.sim.physics_manager.get_model()
                diagnostic = {
                    "task": args.task,
                    "mu": requested_mu,
                    "mu_range": [low_mu, high_mu],
                    "sampled_mu": sampled_mu.tolist(),
                    "nacon": data.nacon.numpy().tolist(),
                    "contact_fields": [x for x in dir(data.contact) if not x.startswith("_")],
                    "friction": friction.tolist(),
                    "geom_ids": data.contact.geom.numpy()[:count].tolist(),
                    "geom_friction": solver.mjw_model.geom_friction.numpy().tolist(),
                    "geom_priority": solver.mjw_model.geom_priority.numpy().tolist(),
                    "shape_labels": list(model.shape_label),
                    "shape_mu": model.shape_material_mu.numpy().tolist(),
                    "arena": cfg.scene.track.spawn.usd_path if cfg.scene.terrain is None else None,
                    "accepted_preflight": False,
                }
                for key in ("worldid", "dist", "dim"):
                    if hasattr(data.contact, key):
                        diagnostic[key] = getattr(data.contact, key).numpy()[:count].tolist()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
            assert material_pass, np.unique(friction[:, :2])
            push = env.event_manager.get_term_cfg("push_robot").func
            ids = torch.arange(count_envs, device=env.device)
            before = robot.data.root_vel_w.torch.clone()
            pose = robot.data.root_link_pos_w.torch.clone()
            push(env, ids, x=0.03, y=0.02)
            after = robot.data.root_vel_w.torch.clone()
            actual_delta = after - before
            impulse_pass = bool(torch.allclose(actual_delta, push.last_delta, atol=1e-5))
            assert impulse_pass, (actual_delta, push.last_delta)
            assert torch.equal(pose, robot.data.root_link_pos_w.torch)
            action = env.action_manager.get_term("joint_pos")
            policy_terms = dict(
                zip(
                    env.observation_manager.active_terms["policy"],
                    env.observation_manager._group_obs_term_cfgs["policy"],
                    strict=True,
                )
            )
            buffers = {
                "action": action.transport,
                **{
                    channel: policy_terms[term].func.buffer
                    for channel, term in (
                        ("gyro", "base_ang_vel"),
                        ("gravity", "projected_gravity"),
                        ("q", "joint_pos"),
                        ("qd", "joint_vel"),
                    )
                },
            }
            focus = None
            if lag_enabled:
                focus = env._robust_imu_action_lag_cohort
                expected = torch.zeros_like(focus)
                mixed = (~env._robust_nominal_cohort).nonzero().flatten()
                if args.upper_mu_lag_focus:
                    mixed = mixed[len(mixed) // 2 :]
                expected[mixed[::2][: len(mixed) // 2]] = True
                assert torch.equal(focus, expected)
                assert not (focus & env._robust_nominal_cohort).any()
                if lower is not None and count_envs == 512 and args.nominal_fraction == 0.25:
                    assert int(focus.sum()) == (96 if args.upper_mu_lag_focus else 192)
                    assert int((focus.cpu().numpy() & lower).sum()) == (
                        0 if args.upper_mu_lag_focus else 96
                    )
                    assert int((focus.cpu().numpy() & ~lower & ~cohort).sum()) == 96
                    if args.upper_mu_lag_focus:
                        assert not (focus.cpu().numpy() & endpoint).any()
            endpoint_lag = None
            effective_focus = focus
            if args.endpoint_lag_rehearsal:
                endpoint_lag = env._robust_endpoint_lag_cohort
                expected_endpoint_lag = torch.zeros_like(endpoint_lag)
                endpoint_ids = torch.as_tensor(endpoint, device=env.device).nonzero().flatten()
                expected_endpoint_lag[endpoint_ids[::3][: len(endpoint_ids) // 3]] = True
                assert torch.equal(endpoint_lag, expected_endpoint_lag)
                assert not (endpoint_lag & focus).any()
                if count_envs == 512 and args.nominal_fraction == 0.25:
                    assert int(endpoint_lag.sum()) == 32
                    assert torch.equal(
                        endpoint_lag.nonzero().flatten(),
                        torch.arange(128, 320, 6, device=env.device),
                    )
                effective_focus = focus | endpoint_lag
            else:
                assert not hasattr(env, "_robust_endpoint_lag_cohort")
            gyro_focus = None
            if args.upper_gyro_lag_focus:
                gyro_focus = env._robust_upper_gyro_lag_cohort
                expected_gyro = torch.zeros_like(gyro_focus)
                upper_ids = (~env._robust_nominal_cohort).nonzero().flatten()
                upper_ids = upper_ids[len(upper_ids) // 2 :]
                expected_gyro[upper_ids[1 :: 4 if args.upper_gyro_lag_half_focus else 2]] = True
                if args.upper_gyro_lag_three_quarter_focus:
                    expected_gyro[upper_ids[7::8]] = False
                assert torch.equal(gyro_focus, expected_gyro)
                assert not (gyro_focus & (effective_focus | env._robust_nominal_cohort)).any()
                if count_envs == 512 and args.nominal_fraction == 0.25:
                    expected_count = (
                        72
                        if args.upper_gyro_lag_three_quarter_focus
                        else 48
                        if args.upper_gyro_lag_half_focus
                        else 96
                    )
                    assert int(gyro_focus.sum()) == expected_count
            else:
                assert not hasattr(env, "_robust_upper_gyro_lag_cohort")
            for channel, buffer in buffers.items():
                assert ((buffer.delay >= 0) & (buffer.delay <= 1)).all()
                assert not buffer.delay[env._robust_nominal_cohort].any()
                if focus is not None:
                    expected_delay = buffer.pre_focus_delay.clone()
                    if channel in ("action", "gyro", "gravity"):
                        expected_delay[effective_focus] = 1
                    if gyro_focus is not None and channel == "gyro":
                        expected_delay[gyro_focus] = 1
                    expected_delay[env._robust_nominal_cohort] = 0
                    assert torch.equal(buffer.delay, expected_delay)
                else:
                    assert not hasattr(buffer, "pre_focus_delay")
            if cohort.any():
                assert np.allclose(np.asarray(masses)[cohort], 1.2972317934, atol=1e-6)
                assert not action.transport.delay[env._robust_nominal_cohort].any()
                assert not actual_delta[env._robust_nominal_cohort].any()
                nominal_kp = motor.stiffness[env._robust_nominal_cohort]
                assert torch.allclose(nominal_kp, torch.full_like(nominal_kp, 8.0))
            report = {
                "task": args.task,
                "mu": requested_mu,
                "mu_range": [low_mu, high_mu],
                "num_envs": count_envs,
                "sampled_mu": sampled_mu.tolist(),
                "contact_count": count,
                "mu_split": args.mu_split,
                "lower_mu_cohort": None if lower is None else lower.tolist(),
                "mu_endpoint_focus": args.mu_endpoint_focus,
                "endpoint_mu_cohort": None if endpoint is None else endpoint.tolist(),
                "pre_endpoint_mu": None
                if endpoint is None
                else material_term.pre_endpoint_mu.cpu().tolist(),
                "contact_world_ids": world_ids.tolist(),
                "contact_mu_pass": material_pass,
                "contact_friction": friction.tolist(),
                "geom_priority_unique": np.unique(solver.mjw_model.geom_priority.numpy()).tolist(),
                "contact_geom_ids": data.contact.geom.numpy()[:count].tolist(),
                "loaded_base_masses_kg": masses,
                "servo_ranges": gains,
                "solver_body_masses_kg": solver_masses.tolist(),
                "solver_mass_pass": mass_solver_pass,
                "action_delay_steps": action.transport.delay.cpu().tolist(),
                "impulse_pass": impulse_pass,
                "actual_delta_v": actual_delta.cpu().tolist(),
                "sampled_delta_v": push.last_delta.cpu().tolist(),
                "actor_shape": list(obs["policy"].shape),
                "critic_shape": list(obs["critic"].shape),
                "actuator_parameters": {
                    name: getattr(motor, name).cpu().tolist() for name in gains
                },
                "imu_action_lag_focus": lag_enabled,
                "imu_action_lag_upper_only": args.upper_mu_lag_focus,
                "endpoint_imu_action_lag_focus": args.endpoint_lag_rehearsal,
                "upper_gyro_lag_focus": args.upper_gyro_lag_focus,
                "upper_gyro_lag_half_focus": args.upper_gyro_lag_half_focus,
                "upper_gyro_lag_three_quarter_focus": args.upper_gyro_lag_three_quarter_focus,
                "upper_gyro_lag_cohort": None if gyro_focus is None else gyro_focus.cpu().tolist(),
                "endpoint_lag_cohort": None
                if endpoint_lag is None
                else endpoint_lag.cpu().tolist(),
                "imu_action_lag_focus_cohort": None if focus is None else focus.cpu().tolist(),
                "delay_steps": {k: v.delay.cpu().tolist() for k, v in buffers.items()},
                "pre_focus_delay_steps": None
                if focus is None
                else {k: v.pre_focus_delay.cpu().tolist() for k, v in buffers.items()},
                "rng_sha256": {
                    "cpu": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    "cuda": hashlib.sha256(
                        torch.cuda.get_rng_state(env.device).cpu().numpy().tobytes()
                    ).hexdigest(),
                },
                "nominal_fraction": args.nominal_fraction,
                "nominal_cohort": cohort.tolist(),
                "accepted_preflight": True,
                "hardware_qualified": False,
            }
            if payload_metadata is not None:
                from tools.batched_payload_properties import read_batched_properties

                report["payload_runtime"] = read_batched_properties(
                    env, payload_metadata, properties_by_world=properties_by_world
                )
                report["payload_sha256"] = args.usd_sha256
                report["payload_metadata_sha256"] = args.metadata_sha256
                if mixture is not None:
                    assert (
                        len(first_runtime) == 1 and mixture.mass_unchanged and mixture.rng_unchanged
                    )
                    report["payload_initial_runtime"] = first_runtime[0]
                    report["payload_first_physics_tick"] = 1
                    report["payload_distribution"] = dict(
                        case_index=mixture.case_index.cpu().tolist(),
                        stratum_key=mixture.stratum_key.cpu().tolist(),
                        case_names=list(mixture.case_names),
                        metadata_sha256=list(mixture.metadata_sha256),
                        mass_unchanged=True,
                        rng_unchanged=True,
                    )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in (
                            "task",
                            "mu",
                            "contact_count",
                            "accepted_preflight",
                            "servo_ranges",
                        )
                    }
                )
            )
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
