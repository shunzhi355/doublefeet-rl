"""Flat-ground biped rewards measured at actual sole reference points."""

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from doublefeet_rl.gait_math import clearance_target, sole_rectangle_minimum


def sole_state(env, asset_cfg, offsets):
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    quaternion = robot.data.body_link_quat_w.torch[:, ids]
    local = torch.tensor(offsets, device=env.device).expand(env.num_envs, -1, -1)
    arm = quat_apply(quaternion, local)
    position = robot.data.body_link_pos_w.torch[:, ids] + arm
    velocity = robot.data.body_link_lin_vel_w.torch[:, ids] + torch.cross(
        robot.data.body_link_ang_vel_w.torch[:, ids], arm, dim=-1
    )
    return position, velocity


def sole_minimum_height(env, asset_cfg, offsets, sizes):
    position, _ = sole_state(env, asset_cfg, offsets)
    rotation = env.scene[asset_cfg.name].data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    x_axis = position.new_tensor([1, 0, 0]).expand_as(position)
    y_axis = position.new_tensor([0, 1, 0]).expand_as(position)
    return sole_rectangle_minimum(
        position[..., 2] - env.scene.env_origins[:, 2:3],
        quat_apply(rotation, x_axis)[..., 2],
        quat_apply(rotation, y_axis)[..., 2],
        position.new_tensor(sizes)[..., :2],
    )


def support_cost(env, sensor_cfg):
    """Missing desired support plus loaded swing feet. Both feet required at rest."""
    gait = env.command_manager.get_term("gait")
    force = (
        env.scene.sensors[sensor_cfg.name]
        .data.net_normal_forces_w.torch[:, sensor_cfg.body_ids]
        .norm(dim=-1)
    )
    loaded = 1.0 - torch.exp(-(force / 0.5).square())
    desired = gait.desired_contact
    return (desired * (1.0 - loaded) + (1.0 - desired) * loaded).mean(-1)


def sole_slide(env, asset_cfg, offsets, sensor_cfg):
    _, velocity = sole_state(env, asset_cfg, offsets)
    history = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch
    contact = history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(1) > 0.5
    return (velocity[..., :2].square().sum(-1) * contact).sum(-1)


def swing_clearance(env, asset_cfg, offsets):
    gait = env.command_manager.get_term("gait")
    position, _ = sole_state(env, asset_cfg, offsets)
    height = position[..., 2] - env.scene.env_origins[:, 2:3]
    target = clearance_target(gait.foot_phase, gait.command[:, 2])
    return ((height - target).square() * (1.0 - gait.desired_contact)).sum(-1)


def foot_placement(env, asset_cfg, offsets, nominal_xy):
    gait = env.command_manager.get_term("gait")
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
    stride = ((1 - 2 * gait.foot_phase).abs() - 0.5)[..., None]
    target = nominal + stride * stance_time * velocity * gait.moving[:, None, None]
    return (actual - target).square().sum((1, 2))


def standing_posture(env, asset_cfg):
    gait = env.command_manager.get_term("gait")
    return mdp.joint_deviation_l1(env, asset_cfg) * ~gait.moving


def root_height_error(env, target_height):
    height = env.scene["robot"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (height - target_height).square()


def root_too_low(env, minimum_height):
    height = env.scene["robot"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return height < minimum_height


class JointTargetSmoothness(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        target = env.action_manager.get_term("joint_pos").processed_actions
        self.previous = torch.zeros_like(target)
        self.delta = torch.zeros_like(target)
        self.samples = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0
        self.delta[ids] = 0
        self.samples[ids] = 0

    def __call__(self, env):
        target = env.action_manager.get_term("joint_pos").processed_actions
        delta = target - self.previous
        cost = delta.square().sum(-1) * (self.samples >= 1)
        cost += (delta - self.delta).square().sum(-1) * (self.samples >= 2)
        self.previous.copy_(target)
        self.delta.copy_(delta)
        self.samples += 1
        return cost
