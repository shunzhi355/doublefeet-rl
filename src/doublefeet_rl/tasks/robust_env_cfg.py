"""Bounded stage-one sim-to-real adaptation; separate task IDs preserve v2."""

from dataclasses import fields
from pathlib import Path

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from doublefeet_rl.tasks.command_env_cfg import (
    DoubleFeetCommandLineEnvCfg,
    DoubleFeetCommandWalkEnvCfg,
)
from doublefeet_rl.tasks.env_cfg import EventsCfg
from doublefeet_rl.tasks.mdp import robustness as robust

ROOT = Path(__file__).resolve().parents[3]


@configclass
class RobustEventsCfg(EventsCfg):
    payload_mass = EventTermCfg(
        func=robust.RandomizePayloadMass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "mass_distribution_params": (-0.1, 0.1), "operation": "add",
                "recompute_inertia": False},
    )
    servo_variation = EventTermCfg(
        func=robust.RandomizeServos, mode="reset",
        params={"kp_range": (0.9, 1.1), "kd_range": (0.9, 1.1),
                "strength_range": (0.85, 1.0), "speed_range": (0.85, 1.0)},
    )
    push_robot = EventTermCfg(
        func=robust.VelocityImpulse, mode="interval", interval_range_s=(5.0, 10.0),
        params={"x": 0.03, "y": 0.02, "yaw": 0.0},
    )


def configure_robust(cfg, *, line):
    if isinstance(cfg.actions.joint_pos, robust.DelayedJointActionCfg):
        return
    old = cfg.events
    cfg.events = RobustEventsCfg(
        **{f.name: getattr(old, f.name) for f in fields(old) if f.init}
    )
    cfg.events.push_robot = RobustEventsCfg().push_robot
    cfg.events.physics_material.func = robust.RandomizeContactMaterial
    cfg.events.physics_material.params["static_friction_range"] = (0.65, 1.1)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.65, 1.1)
    cfg.events.physics_material.params["stratify_at"] = None
    cfg.events.physics_material.params["endpoint_focus"] = False
    if line:
        cfg.scene.track.spawn.usd_path = str(ROOT / "outputs/robust_inputs/arena_floor_mu0p2.usda")
    else:
        cfg.scene.terrain.physics_material.static_friction = 0.2
        cfg.scene.terrain.physics_material.dynamic_friction = 0.2
    old = cfg.actions.joint_pos
    args = {f.name: getattr(old, f.name) for f in fields(old) if f.init and f.name != "class_type"}
    cfg.actions.joint_pos = robust.DelayedJointActionCfg(**args)
    for term, source in (("base_ang_vel", "gyro"), ("projected_gravity", "gravity"),
                         ("joint_pos", "q"), ("joint_vel", "qd")):
        obs = getattr(cfg.observations.policy, term)
        obs.func = robust.DelayedMeasurement
        obs.params = {**obs.params, "source": source, "delay_steps": (0, 1)}
    # Critic stays uncorrupted/undelayed. Policy inputs/order/scale remain 44 x 5.
    cfg.scene.robot.spawn.usd_path = str(ROOT / "outputs/robust_inputs/base_plus1kg.usd")


@configclass
class DoubleFeetRobustWalkEnvCfg(DoubleFeetCommandWalkEnvCfg):
    nominal_fraction: float = 0.
    imu_action_lag_focus: bool = False
    imu_action_lag_upper_only: bool = False
    endpoint_imu_action_lag_focus: bool = False
    upper_gyro_lag_focus: bool = False
    upper_gyro_lag_half_focus: bool = False
    upper_gyro_lag_three_quarter_focus: bool = False

    def __post_init__(self):
        super().__post_init__()
        configure_robust(self, line=False)


@configclass
class DoubleFeetRobustLineEnvCfg(DoubleFeetCommandLineEnvCfg):
    nominal_fraction: float = 0.
    imu_action_lag_focus: bool = False
    imu_action_lag_upper_only: bool = False
    endpoint_imu_action_lag_focus: bool = False
    upper_gyro_lag_focus: bool = False
    upper_gyro_lag_half_focus: bool = False
    upper_gyro_lag_three_quarter_focus: bool = False

    def __post_init__(self):
        super().__post_init__()
        configure_robust(self, line=True)
