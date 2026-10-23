"""Prepare portable URDF, sole collision proxies and metadata without Isaac Lab.

The CAD source is never edited. The runtime base frame is recentered to the CAD
base-link COM, preserving all physical geometry and inertial properties.
"""

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from tools.model_io import mesh_path, origin, read_robot, read_stl, transform, validate, zero_frames

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "models/doublefeet/source"
DEFAULT_OUTPUT = ROOT / "src/doublefeet_rl/assets/data/doublefeet"
JOINTS = ("j1", "j11", "j111", "j1111", "j2", "j21", "j211", "j2111", "j3", "j4")
FEET = ("1111Link", "2111Link")
LINK_NAMES = {
    "base_link": "base_link",
    "1Link": "right_hip",
    "11Link": "right_thigh",
    "111Link": "right_shank",
    "1111Link": "right_foot",
    "2Link": "left_hip",
    "21Link": "left_thigh",
    "211Link": "left_shank",
    "2111Link": "left_foot",
    "3Link": "right_arm",
    "4Link": "left_arm",
}


def fmt(values):
    return " ".join(f"{v:.12g}" for v in values)


def add_box(link, name, lower, upper):
    if np.any(upper <= lower):
        raise ValueError(f"Invalid collision box: {name}")
    collision = ET.SubElement(link, "collision", name=name)
    ET.SubElement(collision, "origin", xyz=fmt((lower + upper) / 2), rpy="0 0 0")
    geometry = ET.SubElement(collision, "geometry")
    ET.SubElement(geometry, "box", size=fmt(upper - lower))


def prepare(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and generated output must be disjoint")
    source_urdf = source / "urdf/doublefeet.urdf"
    root = read_robot(source_urdf)
    summary = validate(root)
    actual = [j.get("name") for j in root.findall("joint")]
    if actual != list(JOINTS):
        raise ValueError(f"Unexpected joint order: {actual}")
    # Load and validate all meshes before writing any generated file.
    meshes = {}
    for mesh in root.findall(".//mesh"):
        path = mesh_path(mesh.get("filename"), source_urdf, source)
        meshes[path.name] = (path, read_stl(path))
    base = root.find("link[@name='base_link']")
    reference = origin(base.find("inertial/origin"))[:3, 3].copy()
    for block in list(base):
        if block.tag in ("visual", "collision", "inertial"):
            element = block.find("origin")
            if element is None:
                element = ET.SubElement(block, "origin", xyz="0 0 0", rpy="0 0 0")
            element.set("xyz", fmt(origin(element)[:3, 3] - reference))
    for joint in root.findall("joint"):
        if joint.find("parent").get("link") == "base_link":
            element = joint.find("origin")
            element.set("xyz", fmt(origin(element)[:3, 3] - reference))
    foot_offsets, foot_sizes = [], []
    for foot in FEET:
        link = root.find(f"link[@name='{foot}']")
        visual = link.find("visual")
        path = mesh_path(visual.find("geometry/mesh").get("filename"), source_urdf, source)
        vertices = transform(meshes[path.name][1], origin(visual.find("origin")))
        bottom = vertices[:, 2].min()
        # Flat sole extracted from vertices within 0.5 mm of the lowest surface.
        sole = vertices[vertices[:, 2] <= bottom + 0.0005]
        lower = np.array([*sole[:, :2].min(0), bottom])
        upper = np.array([*sole[:, :2].max(0), bottom + 0.005])
        if np.any(upper[:2] - lower[:2] < 0.01):
            raise ValueError(f"Cannot infer sole patch for {foot}; inspect CAD")
        for collision in list(link.findall("collision")):
            link.remove(collision)
        add_box(link, f"{foot}_sole", lower, upper)
        # Remaining ankle/servo envelope is kept above the sole.
        housing = vertices[vertices[:, 2] > bottom + 0.005 + 1e-6]
        housing_lower, housing_upper = housing.min(0) - 0.0001, housing.max(0) + 0.0001
        housing_lower[2] = bottom + 0.005 - 0.0001
        add_box(link, f"{foot}_housing", housing_lower, housing_upper)
        foot_offsets.append([*(lower[:2] + upper[:2]) / 2, bottom])
        foot_sizes.append((upper - lower).tolist())
    for mesh in root.findall(".//mesh"):
        mesh.set("filename", "meshes/" + Path(mesh.get("filename")).name)
    frames = zero_frames(root)
    world_vertices = []
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            name = Path(visual.find("geometry/mesh").get("filename")).name
            world_vertices.append(
                transform(meshes[name][1], frames[link.get("name")] @ origin(visual.find("origin")))
            )
    all_vertices = np.concatenate(world_vertices)
    sole_world = np.stack(
        [
            transform(np.asarray([p]), frames[name])[0]
            for name, p in zip(FEET, foot_offsets, strict=True)
        ]
    )
    nominal_height = -float(sole_world[:, 2].min())
    if not 0.05 < nominal_height < 0.5:
        raise ValueError(f"Unexpected scale/standing height: {nominal_height}")
    if all_vertices[:, 2].min() < sole_world[:, 2].min() - 0.001:
        raise ValueError("A non-foot component extends below the sole")
    metadata = {
        **summary,
        "joint_names": list(JOINTS),
        "foot_names": [LINK_NAMES[name] for name in FEET],
        "source_to_runtime_links": LINK_NAMES,
        "base_frame_shift_from_source_m": reference.tolist(),
        "nominal_root_height_m": nominal_height,
        "spawn_clearance_m": 0.002,
        "foot_sole_offsets": [list(map(float, p)) for p in foot_offsets],
        "foot_sole_box_sizes": foot_sizes,
        "nominal_foot_xy": sole_world[:, :2].tolist(),
        "joint_limits": {
            j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()}
            for j in root.findall("joint")
        },
        "source_sha256": hashlib.sha256(source_urdf.read_bytes()).hexdigest(),
        "mesh_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, (path, _) in meshes.items()
        },
        "collision_note": (
            "5 mm sole box + ankle AABB per foot; other links use importer convex hull"
        ),
        "validation": "Static geometry/inertia checks only; dynamic stability not established",
    }
    # Numeric-leading CAD link names are invalid USD identifiers; use explicit names.
    for link in root.findall("link"):
        link.set("name", LINK_NAMES[link.get("name")])
    for joint in root.findall("joint"):
        for tag in ("parent", "child"):
            node = joint.find(tag)
            node.set("link", LINK_NAMES[node.get("link")])
    output.mkdir(parents=True, exist_ok=True)
    (output / "meshes").mkdir(exist_ok=True)
    for name, (path, _) in meshes.items():
        shutil.copy2(path, output / "meshes" / name)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output / "robot.urdf", encoding="utf-8", xml_declaration=True)
    (output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {**summary, "nominal_root_height_m": nominal_height, "output": str(output)}, indent=2
        )
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
