"""Bound normalized policy output and motor targets, preserving joint order."""

import torch
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from doublefeet_rl.control import joint_targets


class BoundedJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._lower, self._upper = limits[..., 0].clone(), limits[..., 1].clone()

    def process_actions(self, actions: torch.Tensor):
        # raw_actions is what the observation manager returns as previous policy action.
        self._raw_actions[:] = actions
        self._processed_actions[:] = joint_targets(
            actions, self._offset, self._scale, self._lower, self._upper
        )


@configclass
class BoundedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = BoundedJointPositionAction
