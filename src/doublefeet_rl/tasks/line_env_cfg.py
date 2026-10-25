"""RGB camera + gyro + ideal AHRS baseline, preserving the 220-input actor."""

import math
from dataclasses import fields

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import CameraCfg, ImuCfg, PvaCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from doublefeet_rl.tasks.env_cfg import RewardsCfg, TerminationsCfg
from doublefeet_rl.tasks.mdp import line_follow
from doublefeet_rl.tasks.track_env_cfg import DoubleFeetTrackPreviewEnvCfg, TrackSceneCfg


@configclass
class LineSceneCfg(TrackSceneCfg):
    line_camera: CameraCfg | None = None
    imu: ImuCfg | None = None
    ahrs_reference: PvaCfg | None = None


@configclass
class LineRewardsCfg(RewardsCfg):
    constant_speed = RewardTermCfg(func=line_follow.constant_track_speed, weight=3.0)
    centered_progress = RewardTermCfg(func=line_follow.centered_progress, weight=2.0)


@configclass
class LineTerminationsCfg(TerminationsCfg):
    off_track = TerminationTermCfg(func=line_follow.off_track)
    line_lost = TerminationTermCfg(func=line_follow.line_lost)


@configclass
class DoubleFeetLineFollowEnvCfg(DoubleFeetTrackPreviewEnvCfg):
    def __post_init__(self):
        # configclass copies invoke post_init: preserve user CLI overrides on copy.
        if isinstance(self.scene, LineSceneCfg) and self.scene.line_camera is not None:
            return
        super().__post_init__()
        self.scene = LineSceneCfg(
            **{f.name: getattr(self.scene, f.name) for f in fields(self.scene) if f.init}
        )
        self.scene.num_envs = 32
        self.scene.env_spacing = 5.0
        base = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
        pitch = math.radians(40)
        self.scene.line_camera = CameraCfg(
            prim_path=base + "/LineCamera",
            update_period=0.04,
            width=160,
            height=120,
            # Newton/Warp renders from CameraData poses. The default False keeps
            # the initialization pose: a robot-mounted camera must follow its frame.
            update_latest_camera_pose=True,
            data_types=["rgb"],
            offset=CameraCfg.OffsetCfg(
                pos=(0.05, 0.0, 0.07),
                rot=(0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)),
                convention="world",
            ),
            spawn=PinholeCameraCfg(
                focal_length=16.0, horizontal_aperture=24.0,
                clipping_range=(0.02, 4.0),
            ),
            renderer_cfg=NewtonWarpRendererCfg(enable_shadows=False),
        )
        self.scene.imu = ImuCfg(prim_path=base, update_period=0.01)
        # Emulates a fused attitude output; not a gyro/accelerometer fusion algorithm.
        # Neither global position nor world velocity from this sensor enters the actor.
        self.scene.ahrs_reference = PvaCfg(prim_path=base, update_period=0.02)
        self.commands.base_velocity = line_follow.CameraVelocityCommandCfg()
        self.commands.gait.frequency_hz = (0.8, 0.8)
        self.commands.gait.stance_fraction = (0.70, 0.70)
        self.commands.gait.clearance_m = (0.01, 0.01)
        self.events.reset_base = EventTermCfg(func=line_follow.reset_on_track, mode="reset")
        for group in (self.observations.policy, self.observations.critic):
            group.base_ang_vel.func = mdp.imu_ang_vel
            group.base_ang_vel.params = {"asset_cfg": SceneEntityCfg("imu")}
            group.projected_gravity.func = mdp.pva_projected_gravity
            group.projected_gravity.params = {"asset_cfg": SceneEntityCfg("ahrs_reference")}
        self.observations.policy.enable_corruption = True
        self.rewards = LineRewardsCfg()
        self.rewards.track_lin_vel.weight = 1.0
        self.rewards.track_lin_vel.params["std"] = 0.04
        self.rewards.track_ang_vel.weight = 0.8
        self.rewards.track_ang_vel.params["std"] = 0.15
        self.terminations = LineTerminationsCfg()
        self.episode_length_s = 30.0
        self.sim.render_interval = 2 * self.decimation

    def play_mode(self):
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.events.reset_base.params = {
            "randomize": False, "lateral_range": 0.0, "yaw_range": 0.0
        }
        self.episode_length_s = 150.0
