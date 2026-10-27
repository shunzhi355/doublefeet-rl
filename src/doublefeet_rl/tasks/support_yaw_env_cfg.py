"""Training-only v7: one bounded yaw reward change; v5 evaluation remains untouched."""

from copy import deepcopy

from isaaclab.utils import configclass

from doublefeet_rl.tasks.aligned_env_cfg import AlignedMemoryWalkEnvCfg
from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error


@configclass
class SupportYawMemoryWalkEnvCfg(AlignedMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.yaw_error.func = support_yaw_error
        self.rewards.yaw_error.params = {
            **self.rewards.yaw_error.params,
            "sensor_cfg": deepcopy(self.rewards.support.params["sensor_cfg"]),
            "extra_fraction": 0.1,
            "lead_steps": 1,
        }
