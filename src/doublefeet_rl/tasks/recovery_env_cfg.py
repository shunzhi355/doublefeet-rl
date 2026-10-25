"""Unqualified recovery research task; full bounded joints, original motor ratings.

Not compatible with the walking policy despite retaining the 220-value layout:
the action scales and reward/episode semantics deliberately differ. Never load a
walking checkpoint into this task or a recovery checkpoint into the walking task.
"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.parameters import JOINT_NAMES
from doublefeet_rl.tasks.command_env_cfg import DoubleFeetCommandWalkEnvCfg
from doublefeet_rl.tasks.env_cfg import FOOT_SENSOR, MOTORS, NON_FEET, EventsCfg
from doublefeet_rl.tasks.mdp import recovery
from doublefeet_rl.tasks.mdp.robustness import RandomizeContactMaterial
from doublefeet_rl.tasks.mdp.smooth_motion import (
    RequestedTargetRate,
    SmoothJointPositionActionCfg,
    action_overflow,
)
from doublefeet_rl.tasks.robust_env_cfg import ROOT
from doublefeet_rl.tasks.smooth_env_cfg import GaussianDistributionRangeCfg, SmoothPPORunnerCfg


@configclass
class RecoveryEventsCfg(EventsCfg):
    reset_base = EventTermCfg(
        func=recovery.ResetRecovery,
        mode="reset",
        params={"tilt_range_deg": (0, 90), "easy_probability": 0.5},
    )


@configclass
class RecoveryRewardsCfg:
    upright = RewardTermCfg(func=recovery.upright_score, weight=3.0)
    height = RewardTermCfg(func=recovery.height_score, weight=2.0)
    stable = RewardTermCfg(
        func=recovery.stable_standing,
        weight=5.0,
        params={
            "foot_sensor_cfg": FOOT_SENSOR,
            "nonfoot_sensor_cfg": SceneEntityCfg("contact_forces", body_names=NON_FEET),
        },
    )
    neutral = RewardTermCfg(func=recovery.neutral_cost, weight=-0.3)
    torque = RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.005, params={"asset_cfg": MOTORS})
    velocity = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.002, params={"asset_cfg": MOTORS})
    smoothness = RewardTermCfg(func=RequestedTargetRate, weight=-0.1)
    joint_limits = RewardTermCfg(
        func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": MOTORS}
    )
    impact = RewardTermCfg(func=recovery.impact_cost, weight=-0.1)
    failure = RewardTermCfg(func=mdp.is_terminated, weight=-5.0)


@configclass
class RecoveryTerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    escaped = TerminationTermCfg(func=recovery.escaped_recovery_area)


@configclass
class DoubleFeetRecoveryEnvCfg(DoubleFeetCommandWalkEnvCfg):
    def __post_init__(self):
        if isinstance(self.rewards, RecoveryRewardsCfg):
            return
        super().__post_init__()
        self.events = RecoveryEventsCfg()
        self.events.physics_material.func = RandomizeContactMaterial
        self.events.physics_material.params["static_friction_range"] = (0.8, 1.1)
        self.scene.terrain.physics_material.static_friction = 0.2
        self.scene.terrain.physics_material.dynamic_friction = 0.2
        self.scene.robot.spawn.usd_path = str(ROOT / "outputs/robust_inputs/base_plus1kg.usd")
        scales = (0.95, 1.425, 1.425, 0.95, 0.95, 1.425, 1.425, 0.95, 1.9, 1.9)
        self.actions.joint_pos = SmoothJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(JOINT_NAMES),
            preserve_order=True,
            scale=dict(zip(JOINT_NAMES, scales, strict=True)),
            use_default_offset=True,
            max_target_rate=2.0,
            time_constant=0.05,
        )
        command = self.commands.base_velocity
        command.rel_standing_envs = 1.0
        command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards = RecoveryRewardsCfg()
        self.terminations = RecoveryTerminationsCfg()
        self.episode_length_s = 12.0
        self.scene.num_envs = 256


@configclass
class RecoveryPPORunnerCfg(SmoothPPORunnerCfg):
    experiment_name = "doublefeet_recovery"
    actor = SmoothPPORunnerCfg().actor.replace(
        distribution_cfg=SmoothPPORunnerCfg().actor.distribution_cfg.replace(init_std=0.15)
    )
    algorithm = SmoothPPORunnerCfg().algorithm.replace(entropy_coef=0.003)


@configclass
class DoubleFeetSettledRecoveryEnvCfg(DoubleFeetRecoveryEnvCfg):
    def __post_init__(self):
        if self.events.reset_base.func is recovery.ResetSettledRecovery:
            return
        super().__post_init__()
        self.events.reset_base = EventTermCfg(
            func=recovery.ResetSettledRecovery,
            mode="reset",
            params={"pose_file": "", "pose_sha256": "", "standing_probability": 0.25},
        )
        self.events.reset_joints = None  # measured settled q is written by the root reset term


@configclass
class HoldingRecoveryRewardsCfg(RecoveryRewardsCfg):
    hold = RewardTermCfg(
        func=recovery.dense_hold,
        weight=4.0,
        params={
            "foot_sensor_cfg": FOOT_SENSOR,
            "nonfoot_sensor_cfg": SceneEntityCfg("contact_forces", body_names=NON_FEET),
        },
    )
    overflow = RewardTermCfg(func=action_overflow, weight=-50.0, params={"margin": 0.9})
    neutral = RewardTermCfg(func=recovery.neutral_cost, weight=-0.8)
    velocity = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.02, params={"asset_cfg": MOTORS})
    smoothness = RewardTermCfg(func=RequestedTargetRate, weight=-0.3)
    impact = RewardTermCfg(func=recovery.impact_cost, weight=-0.5)


@configclass
class DoubleFeetHoldingRecoveryEnvCfg(DoubleFeetSettledRecoveryEnvCfg):
    def __post_init__(self):
        if isinstance(self.rewards, HoldingRecoveryRewardsCfg):
            return
        super().__post_init__()
        self.rewards = HoldingRecoveryRewardsCfg()
        self.actions.joint_pos.max_target_rate = 1.0
        self.episode_length_s = 20.0
        self.events.reset_base.params["standing_probability"] = 0.5


@configclass
class HoldingRecoveryPPORunnerCfg(RecoveryPPORunnerCfg):
    actor = RecoveryPPORunnerCfg().actor.replace(
        distribution_cfg=GaussianDistributionRangeCfg(init_std=0.08, std_range=(0.025, 0.12))
    )
    algorithm = RecoveryPPORunnerCfg().algorithm.replace(entropy_coef=0.001, desired_kl=0.005)
