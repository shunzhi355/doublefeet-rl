"""Independent track inspection task. This does not teach autonomous lap following."""

from dataclasses import fields

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg

from doublefeet_rl.arena import SPEC, TRACK_DIR
from doublefeet_rl.tasks.env_cfg import DoubleFeetStandEnvCfg


@configclass
class TrackSceneCfg(MySceneCfg):
    """Native velocity scene with a declared, copy-safe static arena field."""

    track: AssetBaseCfg | None = None


@configclass
class DoubleFeetTrackPreviewEnvCfg(DoubleFeetStandEnvCfg):
    """One flat marked arena, fixed start pose, zero velocity commands.

    No camera observation, lap reward or steering controller is introduced.
    The existing Stand/Walk configs and their policy interfaces remain unchanged.
    """

    def __post_init__(self):
        # configclass.copy()/replace() call __post_init__ again. A prepared scene
        # has no TerrainImporter; do not re-enter Rough's terrain-dependent setup.
        # The configclass wrapper still deep-copies fields after this method.
        if (
            isinstance(self.scene, TrackSceneCfg)
            and self.scene.terrain is None
            and self.scene.track is not None
        ):
            return
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 5.0
        # Declare a dataclass field rather than only adding a dynamic attribute:
        # scene.copy()/replace() must retain the arena asset as well.
        self.scene = TrackSceneCfg(
            **{
                field.name: getattr(self.scene, field.name)
                for field in fields(self.scene)
                if field.init
            }
        )
        self.scene.terrain = None
        self.scene.track = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Track",
            spawn=UsdFileCfg(usd_path=str(TRACK_DIR / "arena.usda")),
            collision_group=0,
        )
        z = self.scene.robot.init_state.pos[2]
        self.scene.robot.init_state.pos = (*SPEC.spawn_xy, z)
        self.scene.robot.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # rc1: xyzw
        self.events.reset_base.params["pose_range"] = {}
        self.events.reset_base.params["velocity_range"] = {}
        self.observations.policy.enable_corruption = False
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(3.4, -4.3, 4.5), lookat=(0.0, 0.0, 0.0)
        )

    def play_mode(self):
        # Rough's play_mode dereferences scene.terrain, which is intentionally None.
        ManagerBasedRLEnvCfg.play_mode(self)
        self.scene.num_envs = 1
