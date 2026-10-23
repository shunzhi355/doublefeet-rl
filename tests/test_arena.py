"""Dimension, topology, collision semantics and scale checks without a simulator."""

from dataclasses import replace

import numpy as np
import pytest

from doublefeet_rl.arena import SPEC, arena_meshes, capsule_loop


def test_drawing_dimensions_and_centerline():
    SPEC.validate()
    assert SPEC.track_width == pytest.approx(0.5)
    assert SPEC.center_radius - SPEC.inner_radius == pytest.approx(0.25)
    assert SPEC.outer_radius - SPEC.center_radius == pytest.approx(0.25)
    assert SPEC.metadata()["longitudinal_margin_m"] == pytest.approx(0.2)
    assert SPEC.metadata()["lateral_margin_m"] == pytest.approx(0.2)
    assert SPEC.centerline_length == pytest.approx(2 * 1.22 + 2 * np.pi * 0.77)
    for radius in (SPEC.inner_radius, SPEC.center_radius, SPEC.outer_radius):
        xy = capsule_loop(radius)
        center_x = np.clip(xy[:, 0], -0.61, 0.61)
        distance = np.linalg.norm(xy - np.column_stack((center_x, np.zeros(len(xy)))), axis=1)
        np.testing.assert_allclose(distance, radius, atol=1e-12)
        np.testing.assert_allclose(np.ptp(xy, axis=0), [1.22 + 2 * radius, 2 * radius])
        circumference = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum()
        assert circumference == pytest.approx(2 * 1.22 + 2 * np.pi * radius, rel=2e-5)


def test_geometry_is_closed_and_only_floor_has_collision():
    meshes = arena_meshes()
    assert len(meshes) == 6
    assert [mesh.name for mesh in meshes if mesh.collision] == ["Board"]
    for mesh in meshes:
        assert np.isfinite(mesh.points).all()
        assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.points)
        triangles = mesh.points[mesh.faces]
        area_vectors = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        assert (np.linalg.norm(area_vectors, axis=1) > 1e-12).all()
        edges = np.concatenate(
            (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])
        )
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert (counts == 2).all(), mesh.name
        volume = (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6
        )
        assert volume > 0, mesh.name
        assert mesh.points[:, 0].min() >= -SPEC.board_length / 2 - 1e-12
        assert mesh.points[:, 0].max() <= SPEC.board_length / 2 + 1e-12
        assert mesh.points[:, 1].min() >= -SPEC.board_width / 2 - 1e-12
        assert mesh.points[:, 1].max() <= SPEC.board_width / 2 + 1e-12
        if mesh.name == "Board":
            assert mesh.points[:, 2].max() == 0.0
            assert mesh.points[:, 2].min() == -SPEC.board_thickness
        else:
            assert not mesh.collision
            assert mesh.points[:, 2].min() > 0


def test_start_finish_and_spawn_are_on_upper_straight():
    start = next(m for m in arena_meshes() if m.name == "StartFinish")
    lower, upper = start.points.min(0), start.points.max(0)
    assert (lower[0] + upper[0]) / 2 == pytest.approx(-0.61)
    assert lower[1] == pytest.approx(0.52)
    assert upper[1] == pytest.approx(1.02)
    assert SPEC.spawn_xy == pytest.approx((-0.46, 0.77))
    assert -0.61 < SPEC.spawn_xy[0] < 0.61


@pytest.mark.parametrize(
    "changes",
    [
        {"board_length": 2.0},
        {"center_radius": 0.8},
        {"line_width": 0.6},
        {"arc_segments": 8},
        {"paint_top": 0.0001},
        {"inner_radius": float("nan")},
    ],
)
def test_bad_spec_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(SPEC, **changes).validate()
