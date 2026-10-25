"""URDF-only single-support diagnostic poses; not a walking policy or reset curriculum."""

from functools import lru_cache

import numpy as np

from doublefeet_rl.assets import ASSET_DIR
from doublefeet_rl.parameters import ACTION_SCALE, FOOT_NAMES, JOINT_NAMES, model_metadata
from tools.model_io import origin, read_robot, transform, vector


def forward_frames(robot, positions):
    frames = {"base_link": np.eye(4)}
    for joint in robot.findall("joint"):
        x, y, z = vector(joint.find("axis").get("xyz"))
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        angle = positions[joint.get("name")]
        rotation = np.eye(4)
        rotation[:3, :3] += np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        frames[joint.find("child").get("link")] = (
            frames[joint.find("parent").get("link")] @ origin(joint.find("origin")) @ rotation
        )
    return frames


@lru_cache
def single_support_pose(side=0, roll=0.20):
    if side not in (0, 1) or not 0 < roll <= 0.24:
        raise ValueError("Expected right/left support and roll within the action bound")
    robot = read_robot(ASSET_DIR / "robot.urdf")
    metadata = model_metadata()
    q = np.zeros(10)
    q[3] = -roll if side == 0 else roll
    q[7] = -q[3]
    if (abs(q) > ACTION_SCALE).any():
        raise ValueError("Pose exceeds policy action ranges")
    frames = forward_frames(robot, dict(zip(JOINT_NAMES, q, strict=True)))
    stance_frame = frames[FOOT_NAMES[side]]
    root_rotation = stance_frame[:3, :3].T  # stance sole parallel to the ground
    sole_root = transform(np.array(metadata["foot_sole_offsets"][side]), stance_frame)
    stance_world = np.array([*metadata["nominal_foot_xy"][side], 0.002])
    root_position = stance_world - root_rotation @ sole_root
    # These diagnostic rotations are close to identity; reject unsupported branches.
    w = np.sqrt(1 + root_rotation.trace()) / 2
    if w < 0.9:
        raise ValueError("Unexpected large rotation in support pose")
    xyz = np.array(
        [
            root_rotation[2, 1] - root_rotation[1, 2],
            root_rotation[0, 2] - root_rotation[2, 0],
            root_rotation[1, 0] - root_rotation[0, 1],
        ]
    ) / (4 * w)
    quaternion = np.r_[xyz, w]
    world = np.eye(4)
    world[:3, :3], world[:3, 3] = root_rotation, root_position
    total, weighted = 0.0, np.zeros(3)
    for link in robot.findall("link"):
        mass = float(link.find("inertial/mass").get("value"))
        com = origin(link.find("inertial/origin"))[:3, 3]
        weighted += mass * transform(com, world @ frames[link.get("name")])
        total += mass
    com_world = weighted / total
    half_size = np.array(metadata["foot_sole_box_sizes"][side])[:2] / 2
    support_margin = half_size - abs(com_world[:2] - stance_world[:2])
    minimum_heights = []
    for i, name in enumerate(FOOT_NAMES):
        half = np.array(metadata["foot_sole_box_sizes"][i]) / 2
        corners = np.array(
            [
                [-half[0], -half[1], 0],
                [-half[0], half[1], 0],
                [half[0], -half[1], 0],
                [half[0], half[1], 0],
            ]
        )
        corners += metadata["foot_sole_offsets"][i]
        minimum_heights.append(float(transform(corners, world @ frames[name])[:, 2].min()))
    return {
        "support_side": side,
        "root_pose_xyzw": np.r_[root_position, quaternion].tolist(),
        "joint_position": q.tolist(),
        "center_of_mass_xyz": com_world.tolist(),
        "support_margin_xy_m": support_margin.tolist(),
        "sole_minimum_height_m": minimum_heights,
        "caveat": "Kinematics and CoM projection only; no collision/dynamic stability proof.",
    }


if __name__ == "__main__":
    import json

    print(json.dumps([single_support_pose(0), single_support_pose(1)], indent=2))
