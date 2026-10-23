"""Floating-base biped with ten explicit LX824 motor controllers."""

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg

from doublefeet_rl.actuators import LX824ActuatorCfg
from doublefeet_rl.assets import ASSET_DIR
from doublefeet_rl.parameters import (
    DEFAULT_JOINT_POS,
    JOINT_NAMES,
    MOTOR_ARMATURE,
    NO_LOAD_SPEED,
    model_metadata,
)

MODEL = model_metadata()
DOUBLEFEET_CFG = ArticulationCfg(
    spawn=sim.UsdFileCfg(
        usd_path=str(ASSET_DIR / "robot.usd"),
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, MODEL["nominal_root_height_m"] + MODEL["spawn_clearance_m"]),
        joint_pos=dict(zip(JOINT_NAMES, DEFAULT_JOINT_POS, strict=True)),
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "motors": LX824ActuatorCfg(
            joint_names_expr=list(JOINT_NAMES),
            stiffness=8.0,
            damping=0.15,
            armature=MOTOR_ARMATURE,
            joint_effort_limit=float("inf"),
            joint_velocity_limit=NO_LOAD_SPEED,
        ),
    },
)
