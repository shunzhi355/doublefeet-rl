"""RGB line following with the same whole-sole gait objective as ClearStep.

Kept separate from older LineFollow variants so existing runs remain reproducible.
"""

from dataclasses import fields

from isaaclab.utils import configclass

from doublefeet_rl.tasks.mdp import smooth_motion as motion
from doublefeet_rl.tasks.smooth_env_cfg import (
    DoubleFeetClearStepEnvCfg,
    DoubleFeetSmoothLineEnvCfg,
    SmoothLineRewardsCfg,
)


@configclass
class DoubleFeetClearLineFollowEnvCfg(DoubleFeetSmoothLineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        if self.rewards.clearance.func is motion.normalized_sole_clearance:
            return
        locomotion = DoubleFeetClearStepEnvCfg()
        self.rewards = SmoothLineRewardsCfg(
            **{
                field.name: getattr(locomotion.rewards, field.name)
                for field in fields(locomotion.rewards)
                if field.init
            }
        )
        self.commands.gait = locomotion.commands.gait.copy()
        # The original isotropic constant-speed term penalises the lateral motion
        # needed for weight transfer. Keep command tracking anisotropic and use the
        # existing centred-progress reward for navigation, not this duplicate term.
        self.rewards.constant_speed.weight = 0.0
