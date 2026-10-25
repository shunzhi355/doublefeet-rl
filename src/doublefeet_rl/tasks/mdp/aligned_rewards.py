"""Opt-in post-step gait-clock rewards; legacy rewards and all evaluation gates stay unchanged."""

import torch
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from doublefeet_rl.gait_math import clearance_target, core_clearance_cost
from doublefeet_rl.reward_timing import forecast_gait
from doublefeet_rl.smoothing import normalized_squared_error
from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height, sole_state


def state(env, lead_steps):
    gait = env.command_manager.get_term("gait")
    phase, desired = forecast_gait(gait.phase, gait.command, gait.moving, env.step_dt, lead_steps)
    return gait, phase, desired


def support(env, sensor_cfg, lead_steps=1):
    _, _, desired = state(env, lead_steps)
    force = (
        env.scene.sensors[sensor_cfg.name]
        .data.net_normal_forces_w.torch[:, sensor_cfg.body_ids]
        .norm(dim=-1)
    )
    loaded = 1.0 - torch.exp(-(force / 0.5).square())
    return (desired * (1.0 - loaded) + (1.0 - desired) * loaded).mean(-1)


def clearance(env, asset_cfg, offsets, sizes, tolerance=0.004, lead_steps=1):
    gait, phase, desired = state(env, lead_steps)
    height = sole_minimum_height(env, asset_cfg, offsets, sizes)
    target = clearance_target(phase, gait.command[:, 2])
    return (normalized_squared_error(height - target, tolerance) * (1 - desired)).sum(-1)


def core_clearance(env, asset_cfg, offsets, sizes, lead_steps=1):
    gait, phase, _ = state(env, lead_steps)
    height = sole_minimum_height(env, asset_cfg, offsets, sizes)
    return core_clearance_cost(phase, height, gait.moving)


def placement(env, asset_cfg, offsets, nominal_xy, tolerance=0.03, lead_steps=1):
    gait, phase, _ = state(env, lead_steps)
    robot = env.scene[asset_cfg.name]
    position, _ = sole_state(env, asset_cfg, offsets)
    relative = position - robot.data.root_link_pos_w.torch[:, None]
    rotation = yaw_quat(robot.data.root_link_quat_w.torch)[:, None].expand(-1, 2, -1)
    actual = quat_apply_inverse(rotation, relative)[..., :2]
    nominal = torch.tensor(nominal_xy, device=env.device)[None].expand(env.num_envs, -1, -1)
    command = env.command_manager.get_command("base_velocity")
    rotational = torch.stack((-nominal[..., 1], nominal[..., 0]), dim=-1)
    velocity = command[:, None, :2] + command[:, None, 2:3] * rotational
    stance_time = (gait.command[:, 1] / gait.command[:, 0])[:, None, None]
    stride = ((1 - 2 * phase).abs() - 0.5)[..., None]
    target = nominal + stride * stance_time * velocity * gait.moving[:, None, None]
    return ((actual - target).square().sum((1, 2)) / tolerance**2).clamp_max(8)


def configure_aligned_rewards(cfg):
    for name, function in (
        ("support", support),
        ("clearance", clearance),
        ("placement", placement),
        ("core_clearance", core_clearance),
    ):
        if hasattr(cfg.rewards, name):
            getattr(cfg.rewards, name).func = function
