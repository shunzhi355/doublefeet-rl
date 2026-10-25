"""Ground-clear reset poses from all neutral-pose collision geometry, not a get-up proof.

    The payload has no collision envelope yet; its actual dimensions are pending.
    These templates initialize episodes only. They must never teleport a falling
    robot during a recovery trajectory or count a reset as successful recovery.
"""

import itertools
import json

import numpy as np

from doublefeet_rl.assets import ASSET_DIR
from tools.model_io import mesh_path, origin, read_robot, read_stl, transform, zero_frames


def collision_cloud():
    path = ASSET_DIR / "robot.urdf"
    robot = read_robot(path)
    frames = zero_frames(robot)
    clouds, owners = [], []
    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            mesh, box = geometry.find("mesh"), geometry.find("box")
            if mesh is not None:
                vertices = read_stl(mesh_path(mesh.get("filename"), path))
            elif box is not None:
                size = np.array([float(v) for v in box.get("size").split()])
                vertices = np.array(list(itertools.product((-1., 1.), repeat=3))) * size / 2
            else:
                raise ValueError("Unsupported collision geometry in reset generator")
            frame = frames[link.get("name")] @ origin(collision.find("origin"))
            vertices = transform(vertices, frame)
            clouds.append(vertices)
            owners.extend([link.get("name")] * len(vertices))
    return robot, np.concatenate(clouds), np.asarray(owners)


def templates(clearance=.003):
    if not .001 <= clearance <= .005:
        raise ValueError("Use millimetre-scale initial ground clearance only")
    robot, cloud, owners = collision_cloud()
    result = []
    for direction, axis in (("right_side", (1, 0, 0)), ("left_side", (-1, 0, 0)),
                            ("prone", (0, 1, 0)), ("supine", (0, -1, 0))):
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        for degrees in range(0, 91, 5):
            angle = np.deg2rad(degrees)
            rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
            heights = cloud @ rotation[2]
            root_z = clearance - float(heights.min())
            result.append({"direction": direction, "tilt_deg": degrees,
                           "root_z_m": root_z,
                           "quat_xyzw": [*(np.array(axis) * np.sin(angle / 2)),
                                         float(np.cos(angle / 2))],
                           "lowest_body": str(owners[heights.argmin()]),
                           "minimum_collision_z_m": float(heights.min() + root_z)})
    limits = {j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()}
              for j in robot.findall("joint")}
    return {"templates": result, "joint_limits": limits, "geometry_proof_only": True,
            "recovery_qualified": False, "payload_collision_not_modelled": True,
            "motor_limits_not_increased": True}


if __name__ == "__main__":
    data = templates()
    print(json.dumps({**data, "templates": [v for v in data["templates"]
                                           if v["tilt_deg"] in (0, 90)]}, indent=2))
