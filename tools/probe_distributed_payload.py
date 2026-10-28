"""Check FULL inertia tensors in USD/Newton/MJWarp before using estimated payloads.

Three seconds of zero-action first-episode physics is only a construction preflight,
not a walking, recovery, robustness or hardware acceptance test.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from doublefeet_rl.payload_inertia import tensor_from_principal
from tools.prepare_distributed_payload import sha


def expected_mass_contrast(metadata, delta):
    expected = copy.deepcopy(metadata["bodies_after"])
    if delta is not None:
        if isinstance(delta, bool) or delta not in (-0.1, 0.0, 0.1):
            raise ValueError("Only fixed endpoints of the existing mass domain are allowed")
        expected["base_link"]["mass_kg"] += delta
    return expected


def verify_body(actual_mass, actual_com, actual_tensor, expected):
    tensor = tensor_from_principal(
        expected["diagonal_inertia_kg_m2"], expected["principal_axes_xyzw"]
    )
    np.testing.assert_allclose(actual_mass, expected["mass_kg"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(actual_com, expected["com_m"], rtol=1e-5, atol=1e-7)
    # Off-diagonal components matter: eigenvalue-only comparisons cannot catch rotated tensors.
    np.testing.assert_allclose(actual_tensor, tensor, rtol=2e-4, atol=2e-9)
    return float(np.max(np.abs(np.asarray(actual_tensor) - tensor)))


class ActivePropertyObserver:
    """Inspect after real physics updates; reset updates must not count as samples."""

    def __init__(self, observer, read):
        self.observer, self.read = observer, read
        self.snapshots = []

    def update(self, dt):
        before = self.observer.counter
        result = self.observer.update(dt)
        if self.observer.counter != before and len(self.snapshots) < 10:
            assert self.observer.counter == self.observer.start_counter + len(self.snapshots) + 1
            self.snapshots.append(self.read())
        return result


def read_runtime(env, expected, *, staged_solver=False):
    robot = env.scene["robot"]
    names = list(robot.body_names)
    assert set(names) == set(expected) and env.num_envs == 1
    masses = robot.data.body_mass.torch[0].cpu().numpy()
    centers = robot.data.body_com_pos_b.torch[0].cpu().numpy()
    tensors = robot.data.body_inertia.torch[0].cpu().numpy().reshape(-1, 3, 3)
    model = env.sim.physics_manager.get_model()
    solver = env.sim.physics_manager._solver
    mapping = solver.mjc_body_to_newton.numpy().reshape(-1)
    smass = solver.mjw_model.body_mass.numpy().reshape(-1)
    scom = solver.mjw_model.body_ipos.numpy().reshape(-1, 3)
    sdiag = solver.mjw_model.body_inertia.numpy().reshape(-1, 3)
    squat = solver.mjw_model.body_iquat.numpy().reshape(-1, 4)
    ntensor = model.body_inertia.numpy().reshape(-1, 3, 3)
    nmass = model.body_mass.numpy().reshape(-1)
    ncom = model.body_com.numpy().reshape(-1, 3)
    rows = {}
    for i, name in enumerate(names):
        matches = [
            j for j, label in enumerate(model.body_label) if label.rsplit("/", 1)[-1] == name
        ]
        assert len(matches) == 1, (name, list(model.body_label))
        ni = matches[0]
        solver_ids = np.flatnonzero(mapping == ni)
        assert len(solver_ids) == 1, (name, ni, mapping.tolist())
        si = int(solver_ids[0])
        # MuJoCo body_iquat is wxyz; USD/Newton helper explicitly uses xyzw.
        q = squat[si][[1, 2, 3, 0]]
        stensor = tensor_from_principal(sdiag[si], q)
        errors = {
            "articulation": verify_body(masses[i], centers[i], tensors[i], expected[name]),
            "newton": verify_body(nmass[ni], ncom[ni], ntensor[ni], expected[name]),
            # Manager queues changes until step(), BEFORE the solver physics call.
            # Keep the uncommitted solver values as evidence; require them from substep1.
            "mjwarp": None
            if staged_solver
            else verify_body(smass[si], scom[si], stensor, expected[name]),
        }
        rows[name] = dict(
            mass_kg=float(masses[i]),
            com_m=centers[i].tolist(),
            inertia_body_kg_m2=tensors[i].tolist(),
            newton_mass_kg=float(nmass[ni]),
            newton_com_m=ncom[ni].tolist(),
            newton_inertia_body_kg_m2=ntensor[ni].tolist(),
            newton_index=ni,
            solver_index=si,
            solver_mass_kg=float(smass[si]),
            solver_com_m=scom[si].tolist(),
            solver_inertia_body_kg_m2=stensor.tolist(),
            full_tensor_max_absolute_error=errors,
        )
    if not staged_solver:
        positive = smass[smass > 0]
        np.testing.assert_allclose(np.sort(positive), np.sort(masses), rtol=1e-5, atol=1e-7)
    return dict(
        bodies=rows,
        total_mass_kg=float(masses.sum()),
        solver_properties_verified=not staged_solver,
        phase="configured_before_physics" if staged_solver else "active_properties_verified",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mass-delta",
        type=float,
        choices=(-0.1, 0.0, 0.1),
        help="Use mixed v5 task with fixed existing mass endpoint; keep inertia",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".pt").exists():
        parser.error("Refusing overwrite of preflight evidence")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    assert sha(args.usd) == metadata["payload_sha256"]

    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import NO_LOAD_SPEED
    from tools.probe_physics_impacts import PhysicsObserver, trace_summary

    task = (
        "DoubleFeet-MemoryCommandWalk-v5"
        if args.mass_delta is None
        else "DoubleFeet-MemoryRobustWalk-v5"
    )
    expected = expected_mass_contrast(metadata, args.mass_delta)
    mass_override = (
        []
        if args.mass_delta is None
        else [
            "env.events.payload_mass.params.mass_distribution_params="
            f"[{args.mass_delta},{args.mass_delta}]",
        ]
    )
    cfg, _ = resolve_task_config(
        task,
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=newton_mjwarp",
            "env.scene.robot.spawn.usd_path=" + str(args.usd.resolve()),
            *mass_override,
        ],
    )
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = 1, 2000, 10
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            env.reset()
            configured = read_runtime(env, expected, staged_solver=args.mass_delta is not None)
            observer = PhysicsObserver(env)
            property_observer = ActivePropertyObserver(
                observer, lambda: read_runtime(env, expected)
            )
            env.scene.update = property_observer.update
            failures = []
            first_failure_tick = None
            for tick in range(150):
                obs, reward, terminated, truncated, _ = env.step(
                    torch.zeros(1, 10, device=env.device)
                )
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                if bool((terminated | truncated).any()):
                    first_failure_tick = tick
                    failures = [
                        name
                        for name in env.termination_manager.active_terms
                        if bool(env.termination_manager.get_term(name).any())
                    ]
                    observer.active[:] = False
                    break  # retain the failing step; no later-reset episodes
            env.scene.update = observer.original
            final = read_runtime(env, expected)
            assert len(property_observer.snapshots) == 10
            initial = property_observer.snapshots[0]
            trace = {k: torch.stack(v).cpu() for k, v in observer.records.items()}
            foot_ids = list(
                env.reward_manager.get_term_cfg("support").params["sensor_cfg"].body_ids
            )
            assert len(foot_ids) == 2
            summary = trace_summary(trace, foot_ids, env.physics_dt)
            passed = (
                first_failure_tick is None
                and summary["joint_velocity"]["absolute_peak"] <= 2 * NO_LOAD_SPEED
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            trace_path = args.output.with_suffix(".pt")
            torch.save(trace, trace_path)
            report = dict(
                status="preflight_pass" if passed else "preflight_failed",
                task=task,
                mass_delta_kg=args.mass_delta,
                expected_runtime_bodies=expected,
                mass_variation_inertia_held_fixed=args.mass_delta is not None,
                payload_sha256=sha(args.usd),
                metadata_sha256=sha(args.metadata),
                probe_sha256=sha(__file__),
                source_commit=metadata.get("source_commit"),
                full_inertia_orientation_verified=True,
                configured_before_physics=configured,
                initial_physics_tick=1,
                first_ten_physics_properties=property_observer.snapshots,
                first_active_step_solver_properties_verified=True,
                initial=initial,
                final=final,
                summary=summary,
                sensor_names=list(observer.sensor.sensor_names),
                foot_sensor_indices_right_left=foot_ids,
                first_failure_tick=first_failure_tick,
                failures=failures,
                policy_steps=tick + 1,
                trace_sha256=sha(trace_path),
                neutral_actions_only=True,
                accepted=False,
                hardware_qualified=False,
                scope="3s construction preflight; not policy quality or hardware safety.",
            )
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in (
                            "status",
                            "payload_sha256",
                            "policy_steps",
                            "first_failure_tick",
                            "summary",
                        )
                    }
                )
            )
            if not passed:
                raise RuntimeError("Construction preflight failed; preserve evidence and review")
        finally:
            env.close()


if __name__ == "__main__":
    main()
