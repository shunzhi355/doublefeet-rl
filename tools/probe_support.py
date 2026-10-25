"""Hold a geometrically feasible single-support pose in the actual simulator.

No policy training, no deployment. A successful hold does not prove walking or
that the robot can reach this pose from standing without the diagnostic reset.
"""

import argparse
import json
import math
from pathlib import Path

from tools.support_pose import single_support_pose


def reset_support(env, env_ids):
    import torch

    from doublefeet_rl.parameters import JOINT_NAMES

    robot = env.scene["robot"]
    joints, _ = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    poses = [single_support_pose(i) for i in (0, 1)]
    sides = env_ids % 2
    root_pose = torch.tensor([p["root_pose_xyzw"] for p in poses], device=env.device)[sides]
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    target = torch.tensor([p["joint_position"] for p in poses], device=env.device)[sides]
    q = robot.data.default_joint_pos.torch[env_ids].clone()
    q[:, joints] = target
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids
    )
    robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
    if not hasattr(env, "support_probe_target"):
        env.support_probe_target = torch.zeros(env.num_envs, 10, device=env.device)
    env.support_probe_target[env_ids] = target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not 1 < args.seconds <= 30:
        parser.error("Choose a new report path and duration between 1 and 30 seconds")
    import gymnasium as gym
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.assets.robot import MODEL
    from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height

    task = "DoubleFeet-ClearStep-v1"
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )
    cfg.scene.num_envs = 8
    cfg.seed = 312
    cfg.episode_length_s = args.seconds + 1
    cfg.events.reset_base.func = reset_support
    cfg.events.reset_base.params = {}
    cfg.events.reset_joints = None
    cfg.observations.policy.enable_corruption = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, {"visualizer": None, "visualizer_explicit": True}):
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        try:
            wrapped.reset()
            env = wrapped.unwrapped
            robot = env.scene["robot"]
            action = env.action_manager.get_term("joint_pos")
            slide = env.reward_manager.get_term_cfg("slide").params
            alive = torch.ones(8, device=env.device, dtype=torch.bool)
            sides = torch.arange(8, device=env.device) % 2
            failures = [[] for _ in range(8)]
            seconds = [args.seconds] * 8
            heights, masks, rolls = [], [], []
            max_velocity = 0.0
            with torch.inference_mode():
                for step in range(math.ceil(args.seconds / env.step_dt)):
                    raw = (env.support_probe_target - action._offset) / action._scale
                    _, reward, dones, _ = wrapped.step(raw)
                    if not torch.isfinite(reward).all():
                        raise RuntimeError("Nonfinite support diagnostic")
                    for i in (alive & dones.bool()).nonzero(as_tuple=True)[0].cpu().tolist():
                        seconds[i] = (step + 1) * env.step_dt
                        failures[i] = [
                            n
                            for n in env.termination_manager.active_terms
                            if env.termination_manager.get_term(n)[i].item()
                        ]
                    alive &= ~dones.bool()
                    clear = sole_minimum_height(
                        env, slide["asset_cfg"], slide["offsets"], MODEL["foot_sole_box_sizes"]
                    )
                    heights.append(clear.gather(1, (1 - sides)[:, None]).squeeze(1))
                    masks.append(alive & ((step + 1) * env.step_dt > 1))
                    gravity = robot.data.projected_gravity_b.torch
                    rolls.append(torch.atan2(-gravity[:, 1], -gravity[:, 2]).abs())
                    if alive.any():
                        max_velocity = max(
                            max_velocity, float(robot.data.joint_vel.torch[alive].abs().max())
                        )
                    else:
                        break
            heights, mask, rolls = torch.stack(heights), torch.stack(masks), torch.stack(rolls)
            results = []
            for i in range(8):
                valid = mask[:, i]
                results.append(
                    {
                        "index": i,
                        "support_side": int(sides[i]),
                        "seconds": seconds[i],
                        "failures": failures[i],
                        "swing_minimum_height_mean_m": float(heights[:, i][valid].mean())
                        if valid.any()
                        else None,
                        "swing_minimum_height_min_m": float(heights[:, i][valid].min())
                        if valid.any()
                        else None,
                        "body_roll_mean_deg": float(rolls[:, i][valid].mean()) * 180 / math.pi
                        if valid.any()
                        else None,
                    }
                )
            report = {
                "diagnostic": "fixed_single_support_not_a_walking_policy",
                "survivors": int(alive.sum()),
                "max_joint_speed_rad_s": max_velocity,
                "static_poses": [single_support_pose(0), single_support_pose(1)],
                "results": results,
            }
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("SUPPORT_PROBE", json.dumps(report, indent=2), flush=True)
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
