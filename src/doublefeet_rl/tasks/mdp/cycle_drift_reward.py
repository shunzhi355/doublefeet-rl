"""Training-only privileged reward; no policy inputs, action correction or visual changes."""

import math

import torch
from isaaclab.managers import ManagerTermBase

from doublefeet_rl.cycle_drift import CycleMeanError, cycle_drift_cost


class CycleLateralDrift(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert math.isclose(env.step_dt, .02, rel_tol=0, abs_tol=1e-10)
        assert tuple(env.cfg.commands.gait.frequency_hz) == (1., 1.), "Fixed1Hz gait required"
        self.window = CycleMeanError(env.num_envs, env.device)
        self.cost = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.window.reset(env_ids)
        self.cost[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env):
        if self.window.step != env.common_step_counter:
            command = env.command_manager.get_command("base_velocity")
            velocity = env.scene["robot"].data.root_link_lin_vel_b.torch
            mean = self.window.update(velocity[:, 1] - command[:, 1], env.common_step_counter)
            self.cost.copy_(cycle_drift_cost(
                mean, self.window.count, env.command_manager.get_term("gait").moving
            ))
        return self.cost
