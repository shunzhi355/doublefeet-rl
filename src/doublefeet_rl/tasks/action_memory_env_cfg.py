"""v5 adds available command history only; all v2/v3/v4 dynamics remain unchanged."""

from dataclasses import fields

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.action_memory import requested_action
from doublefeet_rl.tasks.barrier_env_cfg import DoubleFeetBarrierWalkEnvCfg
from doublefeet_rl.tasks.command_env_cfg import (
    DoubleFeetCommandLineEnvCfg,
    DoubleFeetCommandWalkEnvCfg,
)
from doublefeet_rl.tasks.env_cfg import PolicyFrame
from doublefeet_rl.tasks.robust_env_cfg import (
    DoubleFeetRobustLineEnvCfg,
    DoubleFeetRobustWalkEnvCfg,
)
from doublefeet_rl.tasks.smooth_env_cfg import SymmetricPPORunnerCfg


@configclass
class ActionMemoryPolicyFrame(PolicyFrame):
    requested_actions = ObservationTermCfg(func=requested_action)


def configure_memory(cfg):
    if isinstance(cfg.observations.policy, ActionMemoryPolicyFrame):
        return
    old = cfg.observations.policy
    cfg.observations.policy = ActionMemoryPolicyFrame(
        **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
    )


@configclass
class MemoryBarrierWalkEnvCfg(DoubleFeetBarrierWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_memory(self)


@configclass
class MemoryRobustWalkEnvCfg(DoubleFeetRobustWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_memory(self)


@configclass
class MemoryRobustLineEnvCfg(DoubleFeetRobustLineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_memory(self)


@configclass
class MemoryNominalWalkEnvCfg(DoubleFeetCommandWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_memory(self)


@configclass
class MemoryNominalLineEnvCfg(DoubleFeetCommandLineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_memory(self)


@configclass
class MemoryPPORunnerCfg(SymmetricPPORunnerCfg):
    algorithm = SymmetricPPORunnerCfg().algorithm.replace(
        symmetry_cfg=SymmetricPPORunnerCfg().algorithm.symmetry_cfg.replace(
            data_augmentation_func="doublefeet_rl.action_memory:augment_memory_mirror"
        )
    )
