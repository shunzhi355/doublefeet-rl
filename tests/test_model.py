import hashlib
import json

import numpy as np
import pytest
from tools.model_io import mesh_path, origin, read_robot, read_stl, transform, validate, zero_frames
from tools.prepare_model import DEFAULT_OUTPUT, DEFAULT_SOURCE, FEET, LINK_NAMES, prepare

from doublefeet_rl.parameters import JOINT_NAMES, NO_LOAD_SPEED, STALL_TORQUE


def test_portable_geometry_and_inertia_are_preserved():
    source_path = DEFAULT_SOURCE / "urdf/doublefeet.urdf"
    runtime_path = DEFAULT_OUTPUT / "robot.urdf"
    source, runtime = read_robot(source_path), read_robot(runtime_path)
    summary = validate(runtime)
    assert summary["joints"] == 10 and summary["links"] == 11
    assert summary["mass_kg"] == pytest.approx(0.8626931772903091)
    metadata = json.loads((DEFAULT_OUTPUT / "model.json").read_text())
    assert metadata["source_sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_frames, runtime_frames = zero_frames(source), zero_frames(runtime)
    reference = np.asarray(metadata["base_frame_shift_from_source_m"])
    for src in source.findall("link"):
        dst = runtime.find(f"link[@name='{LINK_NAMES[src.get('name')]}']")
        assert dst.find("inertial/mass").attrib == src.find("inertial/mass").attrib
        assert dst.find("inertial/inertia").attrib == src.find("inertial/inertia").attrib
        sv, dv = src.find("visual"), dst.find("visual")
        vertices = read_stl(
            mesh_path(sv.find("geometry/mesh").get("filename"), source_path, DEFAULT_SOURCE)
        )
        new_vertices = read_stl(mesh_path(dv.find("geometry/mesh").get("filename"), runtime_path))
        np.testing.assert_array_equal(vertices, new_vertices)
        expected = transform(vertices, source_frames[src.get("name")] @ origin(sv.find("origin")))
        actual = transform(
            new_vertices, runtime_frames[dst.get("name")] @ origin(dv.find("origin"))
        )
        np.testing.assert_allclose(actual + reference, expected, atol=1e-11)
    assert list(metadata["joint_names"]) == list(JOINT_NAMES)
    for joint in runtime.findall("joint"):
        assert float(joint.find("limit").get("effort")) == pytest.approx(STALL_TORQUE)
        assert float(joint.find("limit").get("velocity")) == pytest.approx(NO_LOAD_SPEED)


def test_sole_proxies_are_coplanar_and_cover_the_foot_geometry():
    path = DEFAULT_OUTPUT / "robot.urdf"
    root = read_robot(path)
    frames = zero_frames(root)
    metadata = json.loads((DEFAULT_OUTPUT / "model.json").read_text())
    for name in FEET:
        link = root.find(f"link[@name='{LINK_NAMES[name]}']")
        visual = link.find("visual")
        vertices = read_stl(mesh_path(visual.find("geometry/mesh").get("filename"), path))
        covered = np.zeros(len(vertices), dtype=bool)
        collisions = link.findall("collision")
        assert len(collisions) == 2
        for collision in collisions:
            center = origin(collision.find("origin"))[:3, 3]
            size = np.fromstring(collision.find("geometry/box").get("size"), sep=" ")
            covered |= (np.abs(vertices - center) <= size / 2 + 1e-6).all(1)
        assert covered.all()
        bottom_z = (
            transform(vertices, frames[LINK_NAMES[name]])[:, 2].min()
            + metadata["nominal_root_height_m"]
        )
        assert bottom_z == pytest.approx(0.0, abs=1e-9)


def test_source_is_protected_and_prepare_is_reproducible(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        prepare(output=DEFAULT_SOURCE / "generated")
    metadata = prepare(output=tmp_path / "prepared")
    assert metadata == json.loads((DEFAULT_OUTPUT / "model.json").read_text())
    assert (tmp_path / "prepared/robot.urdf").read_bytes() == (
        DEFAULT_OUTPUT / "robot.urdf"
    ).read_bytes()
