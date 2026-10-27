"""v10 adds a fixed gentle descent cost to v7; all old tasks remain unchanged."""

from copy import deepcopy

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.mdp.soft_landing_reward import soft_landing
from doublefeet_rl.tasks.support_yaw_env_cfg import SupportYawMemoryWalkEnvCfg


@configclass
class SoftLandingMemoryWalkEnvCfg(SupportYawMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        reference = self.rewards.core_clearance.params
        self.rewards.soft_landing = RewardTermCfg(
            func=soft_landing, weight=-.25,
            params={k: deepcopy(reference[k]) for k in ("asset_cfg", "offsets", "sizes")},
        )
