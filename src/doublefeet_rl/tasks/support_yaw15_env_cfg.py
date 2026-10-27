"""v8 changes only the fixed support-yaw increment; older tasks remain unchanged."""

from isaaclab.utils import configclass

from doublefeet_rl.tasks.mdp.support_yaw15_reward import support_yaw15_error
from doublefeet_rl.tasks.support_yaw_env_cfg import SupportYawMemoryWalkEnvCfg


@configclass
class SupportYaw15MemoryWalkEnvCfg(SupportYawMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.yaw_error.func = support_yaw15_error
        self.rewards.yaw_error.params = {
            k: v for k, v in self.rewards.yaw_error.params.items() if k != "extra_fraction"
        }
