"""v2 changes command input units only; sensor and actuator contracts stay v1."""

from isaaclab.utils import configclass

from doublefeet_rl.parameters import COMMAND_SCALE_V2
from doublefeet_rl.tasks.clear_line_env_cfg import DoubleFeetClearLineFollowEnvCfg
from doublefeet_rl.tasks.smooth_env_cfg import DoubleFeetClearStepEnvCfg


def configure_command_units(cfg):
    for group in (cfg.observations.policy, cfg.observations.critic):
        if group.velocity_commands.scale is None:
            group.velocity_commands.scale = COMMAND_SCALE_V2


@configclass
class DoubleFeetCommandWalkEnvCfg(DoubleFeetClearStepEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_command_units(self)


@configclass
class DoubleFeetCommandLineEnvCfg(DoubleFeetClearLineFollowEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_command_units(self)
