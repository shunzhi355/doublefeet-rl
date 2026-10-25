"""Separate v1 experiments: preserve v0 dynamics and checkpoint semantics."""

from dataclasses import fields

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ImuCfg, PvaCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg

from doublefeet_rl.assets.robot import MODEL
from doublefeet_rl.parameters import ACTION_SCALE, JOINT_NAMES
from doublefeet_rl.tasks.env_cfg import DoubleFeetWalkEnvCfg, RewardsCfg
from doublefeet_rl.tasks.line_env_cfg import DoubleFeetLineFollowEnvCfg, LineRewardsCfg
from doublefeet_rl.tasks.mdp import smooth_motion as motion
from doublefeet_rl.tasks.ppo_cfg import DoubleFeetPPORunnerCfg


@configclass
class SmoothSceneCfg(MySceneCfg):
    imu: ImuCfg | None = None
    ahrs_reference: PvaCfg | None = None


@configclass
class SmoothRewardsCfg(RewardsCfg):
    # Opt-in ablation: zero preserves the behaviour of earlier v1 experiments.
    forward_error = RewardTermCfg(func=motion.forward_tracking_error, weight=0.0)
    yaw_error = RewardTermCfg(func=motion.yaw_tracking_error, weight=0.0)
    action_overflow = RewardTermCfg(
        func=motion.action_overflow, weight=-0.5, params={"margin": 0.9}
    )
    neutral_yaw = RewardTermCfg(
        func=motion.neutral_yaw,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["j1", "j2"])},
    )


@configclass
class SmoothLineRewardsCfg(LineRewardsCfg):
    forward_error = RewardTermCfg(func=motion.forward_tracking_error, weight=0.0)
    yaw_error = RewardTermCfg(func=motion.yaw_tracking_error, weight=0.0)
    action_overflow = RewardTermCfg(
        func=motion.action_overflow, weight=-0.5, params={"margin": 0.9}
    )
    neutral_yaw = RewardTermCfg(
        func=motion.neutral_yaw,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["j1", "j2"])},
    )


def configure_smooth(cfg):
    cls = SmoothLineRewardsCfg if isinstance(cfg.rewards, LineRewardsCfg) else SmoothRewardsCfg
    cfg.rewards = cls(
        **{f.name: getattr(cfg.rewards, f.name) for f in fields(cfg.rewards) if f.init}
    )
    cfg.actions.joint_pos = motion.SmoothJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_NAMES),
        preserve_order=True,
        scale=dict(zip(JOINT_NAMES, ACTION_SCALE, strict=True)),
        use_default_offset=True,
        max_target_rate=2.0,
        time_constant=0.05,
    )
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.actions.func = motion.executed_action
    cfg.rewards.smoothness = RewardTermCfg(func=motion.RequestedTargetRate, weight=-0.3)
    cfg.rewards.clearance.func = motion.normalized_clearance
    cfg.rewards.clearance.weight = -0.3
    cfg.rewards.placement.func = motion.normalized_placement
    cfg.rewards.placement.weight = -0.2
    cfg.rewards.slide.func = motion.normalized_slide
    cfg.rewards.slide.weight = -0.2
    cfg.rewards.support.weight = -0.8
    cfg.rewards.track_lin_vel.weight = 3.0
    cfg.rewards.track_lin_vel.params["std"] = 0.04
    cfg.rewards.track_ang_vel.weight = 1.0
    cfg.rewards.track_ang_vel.params["std"] = 0.15
    cfg.commands.gait.frequency_hz = (0.8, 0.8)
    cfg.commands.gait.stance_fraction = (0.70, 0.70)
    cfg.commands.gait.clearance_m = (0.01, 0.01)


@configclass
class DoubleFeetSmoothWalkEnvCfg(DoubleFeetWalkEnvCfg):
    def __post_init__(self):
        if isinstance(self.actions.joint_pos, motion.SmoothJointPositionActionCfg):
            return
        super().__post_init__()
        configure_smooth(self)
        self.scene = SmoothSceneCfg(
            **{f.name: getattr(self.scene, f.name) for f in fields(self.scene) if f.init}
        )
        self.scene.num_envs = 128
        self.episode_length_s = 20.0
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.03, 0.03)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.resampling_time_range = (20.0, 20.0)
        # Identical sensor sources to final line task; only camera is absent.
        base = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
        self.scene.imu = ImuCfg(prim_path=base, update_period=0.01)
        self.scene.ahrs_reference = PvaCfg(prim_path=base, update_period=0.02)
        for group in (self.observations.policy, self.observations.critic):
            group.base_ang_vel.func = mdp.imu_ang_vel
            group.base_ang_vel.params = {"asset_cfg": SceneEntityCfg("imu")}
            group.projected_gravity.func = mdp.pva_projected_gravity
            group.projected_gravity.params = {"asset_cfg": SceneEntityCfg("ahrs_reference")}


@configclass
class DoubleFeetBalancedWalkEnvCfg(DoubleFeetSmoothWalkEnvCfg):
    """Iteration-three ablation: same controller, anisotropic velocity tolerance."""

    def __post_init__(self):
        super().__post_init__()
        if self.rewards.track_lin_vel.func is motion.track_velocity_anisotropic:
            return
        self.rewards.track_lin_vel = RewardTermCfg(
            func=motion.track_velocity_anisotropic,
            weight=3.0,
            params={"command_name": "base_velocity", "std": 0.02, "lateral_std": 0.08},
        )
        # Match iteration two: only lateral velocity tolerance changes.
        self.rewards.support.weight = -1.6
        self.rewards.clearance.weight = -0.6


@configclass
class DoubleFeetClearStepEnvCfg(DoubleFeetBalancedWalkEnvCfg):
    """Use entire-sole clearance, not a centre point raised by foot rolling."""

    def __post_init__(self):
        super().__post_init__()
        if self.rewards.clearance.func is motion.normalized_sole_clearance:
            return
        self.commands.gait.clearance_m = (0.006, 0.006)
        self.rewards.clearance.func = motion.normalized_sole_clearance
        self.rewards.clearance.params.update(sizes=MODEL["foot_sole_box_sizes"], tolerance=0.004)
        self.rewards.clearance.weight = -1.0
        self.rewards.support.weight = -3.0
        self.rewards.neutral_yaw.weight = -0.6
        self.rewards.action_overflow.weight = -5.0


@configclass
class DoubleFeetSmoothLineEnvCfg(DoubleFeetLineFollowEnvCfg):
    def __post_init__(self):
        if isinstance(self.actions.joint_pos, motion.SmoothJointPositionActionCfg):
            return
        super().__post_init__()
        configure_smooth(self)


@configclass
class SmoothPPORunnerCfg(DoubleFeetPPORunnerCfg):
    num_steps_per_env = 48
    experiment_name = "doublefeet_smooth"

    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class GaussianDistributionRangeCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """Expose the native sampler bounds; defaults reproduce upstream behaviour.

    This affects stochastic training only, not the deterministic policy mean or
    actuator bounds. Experiments must explicitly override the range.
    """

    std_range: tuple[float, float] = (1e-6, 1e6)


@configclass
class SymmetricPPORunnerCfg(SmoothPPORunnerCfg):
    actor = SmoothPPORunnerCfg().actor.replace(
        distribution_cfg=GaussianDistributionRangeCfg(init_std=0.2)
    )
    algorithm = SmoothPPORunnerCfg().algorithm.replace(
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            data_augmentation_func="doublefeet_rl.symmetry:augment_mirror",
            mirror_loss_coeff=0.5,
        )
    )
