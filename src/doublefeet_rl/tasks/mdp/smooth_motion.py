"""Version-one filtered actions and dimensionless gait costs."""

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass

from doublefeet_rl.control import joint_targets
from doublefeet_rl.gait_math import (
    clearance_target,
    core_clearance_cost,
    forward_tracking_cost,
    raw_excess_cost,
    velocity_tracking_score,
    yaw_tracking_cost,
)
from doublefeet_rl.smoothing import normalized_squared_error, smooth_target
from doublefeet_rl.tasks.mdp.actions import (
    BoundedJointPositionAction,
    BoundedJointPositionActionCfg,
)
from doublefeet_rl.tasks.mdp.rewards import foot_placement, sole_minimum_height, sole_state


class SmoothJointPositionAction(BoundedJointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.requested_targets = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        self._processed_actions.copy_(self.requested_targets)

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self.requested_targets.copy_(
            joint_targets(actions, self._offset, self._scale, self._lower, self._upper)
        )

    def apply_actions(self):
        self._processed_actions.copy_(
            smooth_target(
                self.requested_targets,
                self._processed_actions,
                self._env.physics_dt,
                self.cfg.max_target_rate,
                self.cfg.time_constant,
            )
        )
        super().apply_actions()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(env_ids)
        # Root/joint reset events run before ActionManager.reset(). Never carry a
        # target from the previous episode into the reset robot.
        position = self._asset.data.joint_pos.torch[:, self._joint_ids]
        self._processed_actions[ids] = position[ids]
        self.requested_targets[ids] = position[ids]


@configclass
class SmoothJointPositionActionCfg(BoundedJointPositionActionCfg):
    class_type: type = SmoothJointPositionAction
    max_target_rate: float = 2.0
    time_constant: float = 0.05


def executed_action(env):
    """Expose filter state in the previous-action slots; incompatible with v0."""
    action = env.action_manager.get_term("joint_pos")
    return (action.processed_actions - action._offset) / action._scale


def action_overflow(env, margin=0.9):
    action = env.action_manager.action
    return (action.abs() - margin).clamp_min(0).square().mean(-1)


class RequestedTargetRate(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(env.action_manager.action)
        self.ready = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0
        self.ready[ids] = False

    def __call__(self, env):
        action = env.action_manager.action.clamp(-1, 1)
        cost = (action - self.previous).square().mean(-1) * self.ready
        self.previous.copy_(action)
        self.ready[:] = True
        return cost


def normalized_clearance(env, asset_cfg, offsets, tolerance=0.01):
    gait = env.command_manager.get_term("gait")
    position, _ = sole_state(env, asset_cfg, offsets)
    height = position[..., 2] - env.scene.env_origins[:, 2:3]
    target = clearance_target(gait.foot_phase, gait.command[:, 2])
    cost = normalized_squared_error(height - target, tolerance)
    return (cost * (1 - gait.desired_contact)).sum(-1)


def normalized_sole_clearance(env, asset_cfg, offsets, sizes, tolerance=0.004):
    gait = env.command_manager.get_term("gait")
    height = sole_minimum_height(env, asset_cfg, offsets, sizes)
    target = clearance_target(gait.foot_phase, gait.command[:, 2])
    cost = normalized_squared_error(height - target, tolerance)
    return (cost * (1 - gait.desired_contact)).sum(-1)


def swing_core_clearance(env, asset_cfg, offsets, sizes):
    gait = env.command_manager.get_term("gait")
    height = sole_minimum_height(env, asset_cfg, offsets, sizes)
    return core_clearance_cost(gait.foot_phase, height, gait.moving)


def action_excess(env):
    return raw_excess_cost(env.action_manager.action)


def normalized_placement(env, asset_cfg, offsets, nominal_xy, tolerance=0.03):
    return (foot_placement(env, asset_cfg, offsets, nominal_xy) / tolerance**2).clamp_max(8)


def normalized_slide(env, asset_cfg, offsets, sensor_cfg, tolerance=0.03):
    _, velocity = sole_state(env, asset_cfg, offsets)
    force = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch
    contact = force[:, sensor_cfg.body_ids].norm(dim=-1) > 0.5
    cost = normalized_squared_error(velocity[..., :2], tolerance).sum(-1)
    return (cost * contact).mean(-1)


def neutral_yaw(env, asset_cfg, tolerance=0.15):
    position = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids]
    return normalized_squared_error(position, tolerance).mean(-1)


def track_velocity_anisotropic(env, command_name, std=0.02, lateral_std=0.08):
    command = env.command_manager.get_command(command_name)[:, :2]
    velocity = env.scene["robot"].data.root_lin_vel_b.torch[:, :2]
    return velocity_tracking_score(command - velocity, std, lateral_std)


def yaw_tracking_error(env, command_name="base_velocity", tolerance=0.08):
    command = env.command_manager.get_command(command_name)[:, 2]
    velocity = env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2]
    return yaw_tracking_cost(velocity - command, tolerance)


def forward_tracking_error(env, command_name="base_velocity", tolerance=0.03):
    command = env.command_manager.get_command(command_name)[:, 0]
    velocity = env.scene["robot"].data.root_link_lin_vel_b.torch[:, 0]
    return forward_tracking_cost(velocity - command, tolerance)
