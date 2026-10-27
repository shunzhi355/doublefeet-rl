"""Reward-only body yaw change; all actual observations and dynamics untouched."""

import math

from isaaclab.managers import ManagerTermBase

from doublefeet_rl.yaw_change import YawChangeHistory


class BodyYawChange(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not math.isclose(env.step_dt, .02, rel_tol=0., abs_tol=1e-12):
            raise ValueError("Fixed yaw-change objective requires50Hz policy steps")
        self.history = YawChangeHistory(env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2])

    def reset(self, env_ids=None):
        self.history.reset(env_ids)

    def __call__(self, env):
        return self.history.update(env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2],
                                   env.episode_length_buf)
