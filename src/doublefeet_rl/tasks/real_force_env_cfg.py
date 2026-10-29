"""Opt-in v16 preserves270/47 and old domains, adds real force plus dense yaw cost."""

from dataclasses import fields

from isaaclab.managers import EventTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.cycle_drift_env_cfg import CycleDriftMemoryWalkEnvCfg
from doublefeet_rl.tasks.inertia_mixture_env_cfg import MixtureEventsCfg
from doublefeet_rl.tasks.mdp.real_force import RealForceEvent, dense_body_yaw_error


@configclass
class RealForceEventsCfg(MixtureEventsCfg):
    real_force = EventTermCfg(func=RealForceEvent, mode='interval', interval_range_s=(5., 10.),
                             params={'force_max': .5, 'duration_s': .1})


@configclass
class RealForceCycleWalkEnvCfg(CycleDriftMemoryWalkEnvCfg):
    force_capture: bool = False
    force_receipt_directory: str = ''

    def __post_init__(self):
        super().__post_init__()
        old = self.events
        self.events = RealForceEventsCfg(**{f.name:getattr(old, f.name) for f in fields(old) if f.init})
        self.events.push_robot = None
        self.rewards.normalized_body_yaw = RewardTermCfg(func=dense_body_yaw_error,
            weight=-.5, params={'command_name':'base_velocity', 'scale':.06, 'cap':25.})
