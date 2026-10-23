"""Small, dependency-light URDF and binary/ASCII STL readers."""

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def read_stl(path):
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:
            records = np.frombuffer(
                data,
                dtype=np.dtype(
                    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
                ),
                offset=84,
                count=count,
            )
            vertices = records["vertices"].reshape(-1, 3).astype(float)
            if not len(vertices) or not np.isfinite(vertices).all():
                raise ValueError(f"Invalid STL vertices: {path}")
            return vertices
    rows = [
        line.split()[1:]
        for line in data.decode("ascii").splitlines()
        if line.lstrip().startswith("vertex ")
    ]
    vertices = np.asarray(rows, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid ASCII STL: {path}")
    return vertices


def vector(text):
    values = np.asarray([float(x) for x in text.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid xyz/rpy: {text}")
    return values


def origin(element):
    result = np.eye(4)
    if element is None:
        return result
    result[:3, 3] = vector(element.get("xyz", "0 0 0"))
    r, p, y = vector(element.get("rpy", "0 0 0"))
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    result[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    return result


def transform(vertices, frame):
    return vertices @ frame[:3, :3].T + frame[:3, 3]


def zero_frames(root):
    links = {link.get("name") for link in root.findall("link")}
    children = [joint.find("child").get("link") for joint in root.findall("joint")]
    roots = links - set(children)
    if roots != {"base_link"} or len(children) != len(set(children)):
        raise ValueError("Expected one connected, single-parent tree rooted at base_link")
    frames = {"base_link": np.eye(4)}
    pending = list(root.findall("joint"))
    while pending:
        ready = [j for j in pending if j.find("parent").get("link") in frames]
        if not ready:
            raise ValueError("Disconnected or cyclic URDF")
        for joint in ready:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if child not in links:
                raise ValueError(f"Unknown child: {child}")
            frames[child] = frames[parent] @ origin(joint.find("origin"))
            pending.remove(joint)
    if set(frames) != links:
        raise ValueError("Disconnected links")
    return frames


def mesh_path(filename, urdf_path, source_package=None):
    if filename.startswith("package://"):
        if source_package is None:
            raise ValueError("package:// URIs need an explicit source package")
        package, relative = filename[len("package://") :].split("/", 1)
        if package != "doublefeet":
            raise ValueError(f"Unexpected ROS package: {package}")
        base = Path(source_package).resolve()
    else:
        base = Path(urdf_path).resolve().parent
        relative = filename
    path = (base / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def validate(root):
    frames = zero_frames(root)
    masses = []
    for link in root.findall("link"):
        name = link.get("name")
        mass = float(link.find("inertial/mass").get("value"))
        values = link.find("inertial/inertia").attrib
        inertia = np.array(
            [
                [float(values["ixx"]), float(values["ixy"]), float(values["ixz"])],
                [float(values["ixy"]), float(values["iyy"]), float(values["iyz"])],
                [float(values["ixz"]), float(values["iyz"]), float(values["izz"])],
            ]
        )
        eigenvalues = np.linalg.eigvalsh(inertia)
        if mass <= 0 or not np.isfinite(mass) or not np.isfinite(inertia).all():
            raise ValueError(f"Invalid mass/inertia: {name}")
        if eigenvalues[0] <= 0 or eigenvalues[-1] > eigenvalues[:2].sum() + 1e-10:
            raise ValueError(f"Nonphysical inertia tensor: {name}")
        masses.append(mass)
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        axis = vector(joint.find("axis").get("xyz"))
        if joint.get("type") != "revolute" or not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError(f"Unexpected joint/axis: {joint.get('name')}")
        lower, upper, effort, speed = [
            float(limit.get(k)) for k in ("lower", "upper", "effort", "velocity")
        ]
        if not np.isfinite([lower, upper, effort, speed]).all():
            raise ValueError("Nonfinite joint limit")
        if not lower < upper or effort <= 0 or speed <= 0:
            raise ValueError(f"Invalid limits: {joint.get('name')}")
    return {"links": len(frames), "joints": len(root.findall("joint")), "mass_kg": sum(masses)}


def read_robot(path):
    return ET.parse(path).getroot()
