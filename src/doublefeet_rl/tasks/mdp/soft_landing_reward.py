"""Stateless privileged training reward; no new actor inputs or contact-sensor reads."""

from isaaclab.utils.math import quat_apply

from doublefeet_rl.landing import corner_vertical_states, soft_landing_cost
from doublefeet_rl.tasks.mdp.rewards import sole_state


def corner_state(env, asset_cfg, offsets, sizes):
    position, velocity = sole_state(env, asset_cfg, offsets)
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    rotation = robot.data.body_link_quat_w.torch[:, ids]
    x = quat_apply(rotation, position.new_tensor([1., 0., 0.]).expand_as(position))
    y = quat_apply(rotation, position.new_tensor([0., 1., 0.]).expand_as(position))
    omega = robot.data.body_link_ang_vel_w.torch[:, ids]
    return corner_vertical_states(
        position[..., 2] - env.scene.env_origins[:, 2:3], velocity[..., 2], x, y, omega,
        position.new_tensor(sizes)[:, :2],
    )


def soft_landing(env, asset_cfg, offsets, sizes):
    height, vertical = corner_state(env, asset_cfg, offsets, sizes)
    return soft_landing_cost(height, vertical, env.command_manager.get_term("gait").moving)
