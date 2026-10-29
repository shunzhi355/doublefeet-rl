"""Explicit interval force term and instantaneous body-frame yaw reward."""

import torch
from isaaclab.managers import ManagerTermBase

from doublefeet_rl.real_force import BoundedForceController, normalized_yaw_cost
from doublefeet_rl.tasks.mdp.robustness import _nominal


class RealForceEvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert env._real_force_controller is None
        self.controller = BoundedForceController(env, capture=env.cfg.force_capture)
        env._real_force_controller = self.controller

    def __call__(self, env, env_ids, force_max=.5, duration_s=.1):
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        self.controller.schedule(ids, _nominal(env), force_max, duration_s)

    def reset(self, env_ids=None):
        self.controller.reset(env_ids)


def dense_body_yaw_error(env, command_name='base_velocity', scale=.06, cap=25.):
    error = (env.scene['robot'].data.root_link_ang_vel_b.torch[:, 2]
             - env.command_manager.get_command(command_name)[:, 2])
    return normalized_yaw_cost(error, scale, cap)
