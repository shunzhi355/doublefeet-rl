"""v14 exposes latent physical/contact/command state to the critic only."""

from dataclasses import fields

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.action_memory import requested_action
from doublefeet_rl.privileged_critic import critic_contact, critic_cycle_summary, critic_domain
from doublefeet_rl.tasks.action_memory_env_cfg import MemoryPPORunnerCfg
from doublefeet_rl.tasks.cycle_critic_env_cfg import (
    CycleStateCriticFrame,
    CycleStateMemoryWalkEnvCfg,
)


@configclass
class PrivilegedCriticFrame(CycleStateCriticFrame):
    requested_actions = ObservationTermCfg(func=requested_action, history_length=5)
    cycle_summary = ObservationTermCfg(func=critic_cycle_summary)
    domain = ObservationTermCfg(func=critic_domain)
    contact = ObservationTermCfg(func=critic_contact)

    def __post_init__(self):
        super().__post_init__()
        # A group-level0 would override the requested term's5-sample history.
        self.history_length = None


@configclass
class PrivilegedMemoryWalkEnvCfg(CycleStateMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        old = self.observations.critic
        if not isinstance(old, PrivilegedCriticFrame):
            self.observations.critic = PrivilegedCriticFrame(
                **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
            )
        self.observations.critic.history_length = None


@configclass
class PrivilegedPPORunnerCfg(MemoryPPORunnerCfg):
    algorithm = MemoryPPORunnerCfg().algorithm.replace(
        symmetry_cfg=MemoryPPORunnerCfg().algorithm.symmetry_cfg.replace(
            data_augmentation_func='doublefeet_rl.privileged_critic:augment_privileged_mirror'
        )
    )
