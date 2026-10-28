"""Opt-in v11 changes startup payload distribution only; v7 rewards stay exact."""

from dataclasses import fields

from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.mdp.payload_distribution import PayloadDistributionMixture
from doublefeet_rl.tasks.robust_env_cfg import RobustEventsCfg
from doublefeet_rl.tasks.support_yaw_env_cfg import SupportYawMemoryWalkEnvCfg


@configclass
class MixtureEventsCfg(RobustEventsCfg):
    payload_distribution = EventTermCfg(
        func=PayloadDistributionMixture, mode="startup", params={"metadata_directory": ""}
    )


@configclass
class InertiaMixtureMemoryWalkEnvCfg(SupportYawMemoryWalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        old = self.events
        self.events = MixtureEventsCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
        )
