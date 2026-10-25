"""Verify payload masses/inertias in Newton and MJWarp, then a 3s zero-action check."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a runtime probe")
    metadata = json.loads(args.metadata.read_text())
    assert hashlib.sha256(args.usd.read_bytes()).hexdigest() == metadata["payload_sha256"]

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import MOTOR_ARMATURE, NO_LOAD_SPEED

    task = "DoubleFeet-CommandWalk-v2"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[
        "physics=newton_mjwarp", "env.scene.robot.spawn.usd_path=" + str(args.usd.resolve()),
    ])
    cfg.scene.num_envs = 1
    cfg.seed = 2000
    cfg.episode_length_s = 10
    assert cfg.scene.robot.actuators["motors"].armature == MOTOR_ARMATURE
    assert cfg.scene.robot.actuators["motors"].joint_velocity_limit == NO_LOAD_SPEED
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            env.reset()
            robot = env.scene["robot"]
            expected = metadata["bodies_after"]
            names = list(robot.body_names)
            assert set(names) == set(expected)

            def read_properties():
                masses = robot.data.body_mass.torch[0].cpu().numpy()
                com = robot.data.body_com_pos_b.torch[0].cpu().numpy()
                inertia = robot.data.body_inertia.torch[0].cpu().numpy().reshape(-1, 3, 3)
                rows = {}
                for i, name in enumerate(names):
                    e = expected[name]
                    np.testing.assert_allclose(masses[i], e["mass_kg"], rtol=1e-5, atol=1e-7)
                    np.testing.assert_allclose(com[i], e["com_m"], rtol=1e-5, atol=1e-7)
                    np.testing.assert_allclose(
                        np.linalg.eigvalsh(inertia[i]), sorted(e["diagonal_inertia_kg_m2"]),
                        rtol=1e-4, atol=1e-9,
                    )
                    rows[name] = {"mass_kg": float(masses[i]), "com_m": com[i].tolist(),
                                  "inertia_kg_m2": inertia[i].tolist()}
                solver_mass = env.sim.physics_manager._solver.mjw_model.body_mass.numpy().ravel()
                positive = np.sort(solver_mass[solver_mass > 0])
                np.testing.assert_allclose(positive, sorted(masses), rtol=1e-5, atol=1e-7)
                return {"bodies": rows, "total_mass_kg": float(masses.sum()),
                        "solver_positive_masses_kg": positive.tolist()}

            initial = read_properties()
            terminations = {name: 0 for name in env.termination_manager.active_terms}
            max_speed = 0.0
            for _ in range(150):
                obs, reward, _, _, _ = env.step(torch.zeros(1, 10, device=env.device))
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
                max_speed = max(max_speed, float(robot.data.joint_vel.torch.abs().max()))
                for name in terminations:
                    terminations[name] += int(env.termination_manager.get_term(name).sum())
            final = read_properties()
            passed = not any(terminations.values()) and max_speed <= 2 * NO_LOAD_SPEED
            report = {"mass_inertia_verified": True, "zero_action_pass": passed,
                      "seconds": 150 * env.step_dt, "initial": initial, "final": final,
                      "max_joint_speed_rad_s": max_speed, "terminations": terminations,
                      "usd": str(args.usd.resolve()), "payload_sha256": metadata["payload_sha256"],
                      "hardware_qualified": False}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
            print("PAYLOAD_PROBE", json.dumps(report), flush=True)
            if not passed:
                raise RuntimeError("Payload zero-action check failed; inspect the report")
        finally:
            env.close()


if __name__ == "__main__":
    main()
