"""Alternating right/left gait; the command shapes rewards, not joint trajectories."""

from collections.abc import Sequence

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from doublefeet_rl import gait_math


class BipedGaitCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self._command[:] = torch.tensor(
            [cfg.frequency_hz[0], cfg.stance_fraction[0], cfg.clearance_m[0]],
            device=self.device,
        )
        self.phase = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self._command

    @property
    def moving(self):
        return gait_math.is_moving(self._env.command_manager.get_command("base_velocity"))

    @property
    def foot_phase(self):
        return gait_math.foot_phase(self.phase, self.command[:, 1])

    @property
    def desired_contact(self):
        probability = gait_math.stance_probability(self.foot_phase)
        return torch.where(self.moving[:, None], probability, 1.0)

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        ids = torch.arange(self.num_envs, device=self.device)
        if env_ids is not None:
            ids = ids[env_ids]
        self.phase[ids] = torch.rand(len(ids), device=self.device)
        return super().reset(ids)

    def _resample_command(self, env_ids):
        for i, bounds in enumerate(
            (self.cfg.frequency_hz, self.cfg.stance_fraction, self.cfg.clearance_m)
        ):
            self._command[env_ids, i] = torch.empty(len(env_ids), device=self.device).uniform_(
                *bounds
            )

    def _update_command(self):
        self.phase[:] = (self.phase + self._env.step_dt * self.command[:, 0] * self.moving) % 1

    def _update_metrics(self):
        pass


@configclass
class BipedGaitCommandCfg(CommandTermCfg):
    class_type: type = BipedGaitCommand
    resampling_time_range: tuple[float, float] = (6.0, 10.0)
    frequency_hz: tuple[float, float] = (0.6, 1.0)
    stance_fraction: tuple[float, float] = (0.65, 0.75)
    clearance_m: tuple[float, float] = (0.008, 0.015)


def gait_clock(env):
    gait = env.command_manager.get_term("gait")
    return gait_math.clock(gait.foot_phase, gait.moving)
