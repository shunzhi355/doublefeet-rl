"""v4 reward-only refinement: preserve physics, policy input and physical action limits."""

from dataclasses import fields

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.assets.robot import MODEL
from doublefeet_rl.tasks.env_cfg import FEET, OFFSETS
from doublefeet_rl.tasks.mdp import smooth_motion
from doublefeet_rl.tasks.robust_env_cfg import DoubleFeetRobustWalkEnvCfg
from doublefeet_rl.tasks.smooth_env_cfg import SmoothRewardsCfg


@configclass
class BarrierRewardsCfg(SmoothRewardsCfg):
    raw_excess = RewardTermCfg(func=smooth_motion.action_excess, weight=-500.)
    core_clearance = RewardTermCfg(func=smooth_motion.swing_core_clearance, weight=-4.,
                                   params={"asset_cfg": FEET, "offsets": OFFSETS,
                                           "sizes": MODEL["foot_sole_box_sizes"]})


@configclass
class DoubleFeetBarrierWalkEnvCfg(DoubleFeetRobustWalkEnvCfg):
    def __post_init__(self):
        if isinstance(self.rewards, BarrierRewardsCfg):
            return
        super().__post_init__()
        self.rewards = BarrierRewardsCfg(
            **{f.name: getattr(self.rewards, f.name) for f in fields(self.rewards) if f.init}
        )
