"""Model-independent control contract; generated geometry is loaded separately.

Order follows the CAD joint chains: right leg, left leg, right arm, left arm.
'Right' and 'left' assume the model's +Y is robot-left. Verify physical mounting.
All angles are radians; all ten joints are actively controlled.
"""

import json

from doublefeet_rl.assets import ASSET_DIR

JOINT_NAMES = ("j1", "j11", "j111", "j1111", "j2", "j21", "j211", "j2111", "j3", "j4")
FOOT_NAMES = ("right_foot", "left_foot")  # right, left; same order everywhere
ARM_NAMES = ("j3", "j4")
STALL_TORQUE = 1.6671305
NO_LOAD_SPEED = 5.235987756
# Initial output-shaft reflected rotor/gear inertia, NOT a measured LX824 value.
# CAD link inertia alone omits this term. GPU zero-action tests at 2 ms are
# unstable without it; calibrate against real servo transients before deployment.
MOTOR_ARMATURE = 0.0002  # kg m^2
# Kept at the user-approved URDF value. A future speed cap is a separate parameter.
ACTION_SCALE = (0.20, 0.40, 0.50, 0.25, 0.20, 0.40, 0.50, 0.25, 0.20, 0.20)
DEFAULT_JOINT_POS = (0.0,) * 10
PHYSICS_DT = 0.002
DECIMATION = 10
POLICY_DT = PHYSICS_DT * DECIMATION
HISTORY_LENGTH = 5
# omega(3), gravity(3), velocity command(3), q(10), qdot(10), previous action(10),
# gait(frequency,duty,clearance:3), clock(right,left:2)
FRAME_DIM = 44
ACTOR_DIM = FRAME_DIM * HISTORY_LENGTH
CRITIC_DIM = FRAME_DIM + 3
COMMAND_SCALE_V2 = (20.0, 20.0, 5.0)  # vx, vy, yaw command only; NOT motor scaling


def model_metadata():
    path = ASSET_DIR / "model.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Missing prepared model. From the project root run: python -m tools.prepare_model"
        )
    return json.loads(path.read_text(encoding="utf-8"))
