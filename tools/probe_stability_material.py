"""Read actual MJWarp contact mu after startup; no trained-policy acceptance."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("nominal", "lower_robot_friction"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a material probe")

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from tools.validate_stability import OVERRIDES, TASK, cases, prepare_friction_fixture

    root = Path(__file__).resolve().parents[1]
    case = next(c for c in cases() if c["group"] == args.group)
    if args.group == "lower_robot_friction":
        prepare_friction_fixture(root)
    cfg, _ = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *OVERRIDES, *case["extra_overrides"]],
    )
    cfg.scene.num_envs = 1
    cfg.seed = 1990
    cfg.episode_length_s = 10
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = gym.make(TASK, cfg=cfg)
        try:
            env = wrapped.unwrapped
            wrapped.reset()
            for _ in range(25):
                wrapped.step(torch.zeros((1, 10), device=env.device))
            solver = env.sim.physics_manager._solver
            data = solver.mjw_data
            count = int(data.nacon.numpy()[0])
            assert 0 < count <= data.contact.friction.shape[0], count
            friction = data.contact.friction.numpy()[:count]
            expected = 1.0 if args.group == "nominal" else 0.6
            report = {
                "group": args.group, "contact_count": count,
                "contact_geom_ids": data.contact.geom.numpy()[:count].tolist(),
                "contact_friction": friction.tolist(), "expected_tangent_mu": expected,
                "contact_mu_pass": bool(np.allclose(friction[:, :2], expected, atol=1e-6)),
                "geom_priority_unique": np.unique(solver.mjw_model.geom_priority.numpy()).tolist(),
                "geom_friction_unique": np.unique(
                    solver.mjw_model.geom_friction.numpy().reshape(-1, 3), axis=0
                ).tolist(),
                "scope": "One environment, zero actions, 0.5s; material check, not gait quality",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("MATERIAL_PROBE", json.dumps(report), flush=True)
            if not report["contact_mu_pass"]:
                raise RuntimeError("Actual contact mu did not match the proposed test")
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
