"""Independent ten-joint biped tasks using Isaac Lab's native velocity scene."""

from copy import deepcopy

from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg as EventTerm,
)
from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
)
from isaaclab.managers import (
    ObservationTermCfg as ObsTerm,
)
from isaaclab.managers import (
    RewardTermCfg as RewTerm,
)
from isaaclab.managers import (
    SceneEntityCfg,
)
from isaaclab.managers import (
    TerminationTermCfg as DoneTerm,
)
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Noise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from doublefeet_rl.assets.robot import DOUBLEFEET_CFG, MODEL
from doublefeet_rl.parameters import (
    ACTION_SCALE,
    ARM_NAMES,
    DECIMATION,
    FOOT_NAMES,
    HISTORY_LENGTH,
    JOINT_NAMES,
    PHYSICS_DT,
)
from doublefeet_rl.tasks.mdp import rewards as biped
from doublefeet_rl.tasks.mdp.actions import BoundedJointPositionActionCfg
from doublefeet_rl.tasks.mdp.gait import BipedGaitCommandCfg, gait_clock

MOTORS = SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=list(FOOT_NAMES), preserve_order=True)
FOOT_SENSOR = SceneEntityCfg("contact_forces", body_names=list(FOOT_NAMES), preserve_order=True)
OFFSETS = MODEL["foot_sole_offsets"]
NON_FEET = [
    "base_link",
    "right_hip",
    "right_thigh",
    "right_shank",
    "left_hip",
    "left_thigh",
    "left_shank",
    "right_arm",
    "left_arm",
]


@configclass
class PolicyFrame(ObsGroup):
    # Order is part of the deployment contract. Noise only on measurable state.
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Noise(n_min=-0.05, n_max=0.05))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Noise(n_min=-0.02, n_max=0.02))
    velocity_commands = ObsTerm(
        func=mdp.generated_commands, params={"command_name": "base_velocity"}
    )
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": MOTORS},
        noise=Noise(n_min=-0.005, n_max=0.005),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        scale=0.05,
        params={"asset_cfg": MOTORS},
        noise=Noise(n_min=-0.1, n_max=0.1),
    )
    actions = ObsTerm(func=mdp.last_action)
    gait_parameters = ObsTerm(func=mdp.generated_commands, params={"command_name": "gait"})
    gait_clock = ObsTerm(func=gait_clock)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = True
        self.history_length = HISTORY_LENGTH
        self.flatten_history_dim = True


@configclass
class CriticFrame(PolicyFrame):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

    def __post_init__(self):
        super().__post_init__()
        self.history_length = 0
        self.enable_corruption = False


@configclass
class ObservationsCfg:
    policy = PolicyFrame()
    critic = CriticFrame()


@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    track_lin_vel = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.5,
        params={"command_name": "base_velocity", "std": 0.15},
    )
    track_ang_vel = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.4,
        params={"command_name": "base_velocity", "std": 0.3},
    )
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    height = RewTerm(
        func=biped.root_height_error,
        weight=-100.0,
        params={"target_height": MODEL["nominal_root_height_m"]},
    )
    torque = RewTerm(func=mdp.joint_torques_l2, weight=-0.01, params={"asset_cfg": MOTORS})
    acceleration = RewTerm(func=mdp.joint_acc_l2, weight=-1e-7, params={"asset_cfg": MOTORS})
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": MOTORS})
    saturation = RewTerm(func=mdp.applied_torque_limits, weight=-0.01, params={"asset_cfg": MOTORS})
    smoothness = RewTerm(func=biped.JointTargetSmoothness, weight=-0.05)
    posture = RewTerm(func=biped.standing_posture, weight=-0.4, params={"asset_cfg": MOTORS})
    arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(ARM_NAMES))},
    )
    support = RewTerm(func=biped.support_cost, weight=-1.0, params={"sensor_cfg": FOOT_SENSOR})
    slide = RewTerm(
        func=biped.sole_slide,
        weight=-2.0,
        params={"asset_cfg": FEET, "offsets": OFFSETS, "sensor_cfg": FOOT_SENSOR},
    )
    clearance = RewTerm(
        func=biped.swing_clearance,
        weight=-150.0,
        params={"asset_cfg": FEET, "offsets": OFFSETS},
    )
    placement = RewTerm(
        func=biped.foot_placement,
        weight=-5.0,
        params={"asset_cfg": FEET, "offsets": OFFSETS, "nominal_xy": MODEL["nominal_foot_xy"]},
    )
    failure = RewTerm(func=mdp.is_terminated, weight=-10.0)


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)},
            "velocity_range": {},
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": MOTORS},
    )
    base_external_force_torque = None
    push_robot = None


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tilt = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.7})
    too_low = DoneTerm(
        func=biped.root_too_low,
        params={"minimum_height": MODEL["nominal_root_height_m"] * 0.55},
    )
    non_foot_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=NON_FEET),
            "threshold": 1.0,
        },
    )


@configclass
class CurriculumCfg:
    terrain_levels = None


@configclass
class DoubleFeetStandEnvCfg(LocomotionVelocityRoughEnvCfg):
    observations = ObservationsCfg()
    rewards = RewardsCfg()
    events = EventsCfg()
    terminations = TerminationsCfg()
    curriculum = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DOUBLEFEET_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 256
        self.scene.env_spacing = 1.5
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = None
        self.scene.height_scanner = None
        self.scene.sky_light.spawn.texture_file = None
        self.sim.dt = PHYSICS_DT
        self.decimation = DECIMATION
        self.sim.render_interval = DECIMATION
        self.sim.use_newton_actuators = False
        self.sim.physics.newton_mjwarp.num_substeps = 1
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 300
        # configclass deep-copies preset fields: default is not the same object.
        # rc1 NewtonCfg.copy() re-passes its derived class_type to __init__,
        # which rejects it. A deep copy preserves the already-validated config.
        self.sim.physics.default = deepcopy(self.sim.physics.newton_mjwarp)
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(0.65, -0.65, 0.40), lookat=(0.0, 0.0, 0.15)
        )
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        self.scene.contact_forces.update_period = PHYSICS_DT
        self.episode_length_s = 15.0
        self.actions.joint_pos = BoundedJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(JOINT_NAMES),
            preserve_order=True,
            scale=dict(zip(JOINT_NAMES, ACTION_SCALE, strict=True)),
            use_default_offset=True,
        )
        command = self.commands.base_velocity
        command.heading_command = False
        command.debug_vis = False
        command.rel_standing_envs = 1.0
        command.rel_heading_envs = 0.0
        command.ranges.lin_vel_x = (0.0, 0.0)
        command.ranges.lin_vel_y = (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        command.resampling_time_range = (6.0, 10.0)
        self.commands.gait = BipedGaitCommandCfg()

    def play_mode(self):
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.scene.num_envs = 4


@configclass
class DoubleFeetWalkEnvCfg(DoubleFeetStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        self.commands.base_velocity.rel_standing_envs = 0.2
        self.commands.base_velocity.ranges.lin_vel_x = (0.03, 0.12)
