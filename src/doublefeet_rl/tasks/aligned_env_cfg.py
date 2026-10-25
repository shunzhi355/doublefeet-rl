"""Training-only v6 reward timing; actor270/critic47 and every physical setting unchanged."""

from isaaclab.utils import configclass

from doublefeet_rl.tasks.action_memory_env_cfg import MemoryBarrierWalkEnvCfg
from doublefeet_rl.tasks.mdp.aligned_rewards import configure_aligned_rewards


@configclass
class AlignedMemoryWalkEnvCfg(MemoryBarrierWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_aligned_rewards(self)
