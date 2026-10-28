"""Opt-in v13 exposes v12 reward memory only to the critic; old tasks are unchanged."""

from dataclasses import fields

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.cycle_critic import critic_cycle_observation
from doublefeet_rl.tasks.action_memory_env_cfg import MemoryPPORunnerCfg
from doublefeet_rl.tasks.cycle_drift_env_cfg import CycleDriftMemoryWalkEnvCfg
from doublefeet_rl.tasks.env_cfg import CriticFrame


@configclass
class CycleStateCriticFrame(CriticFrame):
    cycle_state = ObservationTermCfg(func=critic_cycle_observation)


@configclass
class CycleStateMemoryWalkEnvCfg(CycleDriftMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        old = self.observations.critic
        if not isinstance(old, CycleStateCriticFrame):
            self.observations.critic = CycleStateCriticFrame(
                **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
            )


@configclass
class CycleStatePPORunnerCfg(MemoryPPORunnerCfg):
    algorithm = MemoryPPORunnerCfg().algorithm.replace(
        symmetry_cfg=MemoryPPORunnerCfg().algorithm.symmetry_cfg.replace(
            data_augmentation_func="doublefeet_rl.cycle_critic:augment_cycle_mirror"
        )
    )
