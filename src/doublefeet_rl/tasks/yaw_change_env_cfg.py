"""v9: add one fixed bounded temporal yaw cost to v7, training only."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.mdp.yaw_change_reward import BodyYawChange
from doublefeet_rl.tasks.support_yaw_env_cfg import SupportYawMemoryWalkEnvCfg


@configclass
class YawChangeMemoryWalkEnvCfg(SupportYawMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.yaw_change = RewardTermCfg(func=BodyYawChange, weight=-.1)
