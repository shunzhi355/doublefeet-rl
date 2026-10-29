"""v15 extends existing actor history to50 samples; all physical configs stay inherited."""

from isaaclab.utils import configclass

from doublefeet_rl.long_history import LONG_HISTORY
from doublefeet_rl.tasks.action_memory_env_cfg import (
    MemoryNominalLineEnvCfg,
    MemoryNominalWalkEnvCfg,
    MemoryRobustLineEnvCfg,
    MemoryRobustWalkEnvCfg,
)
from doublefeet_rl.tasks.privileged_critic_env_cfg import (
    PrivilegedMemoryWalkEnvCfg,
    PrivilegedPPORunnerCfg,
)


@configclass
class LongPrivilegedWalkEnvCfg(PrivilegedMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = LONG_HISTORY


@configclass
class LongNominalWalkEnvCfg(MemoryNominalWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = LONG_HISTORY


@configclass
class LongRobustWalkEnvCfg(MemoryRobustWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = LONG_HISTORY


@configclass
class LongNominalLineEnvCfg(MemoryNominalLineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = LONG_HISTORY


@configclass
class LongRobustLineEnvCfg(MemoryRobustLineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = LONG_HISTORY


@configclass
class LongPPORunnerCfg(PrivilegedPPORunnerCfg):
    algorithm = PrivilegedPPORunnerCfg().algorithm.replace(
        symmetry_cfg=PrivilegedPPORunnerCfg().algorithm.symmetry_cfg.replace(
            data_augmentation_func='doublefeet_rl.long_history:augment_long_mirror'
        )
    )
