"""Opt-in v12 adds one cycle-mean lateral reward to the unchanged v11 mixture."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.inertia_mixture_env_cfg import InertiaMixtureMemoryWalkEnvCfg
from doublefeet_rl.tasks.mdp.cycle_drift_reward import CycleLateralDrift


@configclass
class CycleDriftMemoryWalkEnvCfg(InertiaMixtureMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.cycle_lateral_drift = RewardTermCfg(func=CycleLateralDrift, weight=-.25)
