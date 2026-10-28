import sys

import numpy as np
import pytest
from tools.frame_coordinates import level_velocity, rotation_xyzw, world_to_body


def test_level_velocity_does_not_treat_roll_coupled_vertical_speed_as_lateral_drift():
    angle = np.array([0., .2, -.2])
    q = np.stack((np.sin(angle/2), np.zeros(3), np.zeros(3), np.cos(angle/2)), -1)
    world = np.broadcast_to([.06, 0., .02], (3, 3)).copy()
    before = q.copy(), world.copy()
    body = world_to_body(q, world)
    np.testing.assert_allclose(body[:, 1], np.sin(angle)*.02, atol=1e-15)
    np.testing.assert_allclose(level_velocity(q, world), world, atol=1e-15)
    assert np.array_equal(q, before[0]) and np.array_equal(world, before[1])


def test_yaw_rotation_changes_world_axes_but_preserves_horizontal_forward_left_components():
    yaw = np.linspace(-np.pi, np.pi, 9)
    q = np.stack((np.zeros(9), np.zeros(9), np.sin(yaw/2), np.cos(yaw/2)), -1)
    body = np.broadcast_to([.06, -.004, .01], (9, 3))
    world = np.einsum("...ij,...j->...i", rotation_xyzw(q), body)
    np.testing.assert_allclose(level_velocity(q, world), body, atol=1e-15)
    np.testing.assert_allclose(world_to_body(q, world), body, atol=1e-15)


def test_invalid_quaternion_or_velocity_is_rejected():
    for q, v in [([0, 0, 0, 0], [0, 0, 0]), ([0, 0, 0, 1], [0, 0]),
                 ([0, 0, 0, float("nan")], [0, 0, 0])]:
        with pytest.raises(ValueError):
            level_velocity(q, v)


def test_frame_trace_requires_explicit_destination_before_simulator_import(tmp_path, monkeypatch):
    from tools.evaluate_policy import main

    monkeypatch.setattr(sys, "argv", ["evaluate", "--output", str(tmp_path/"unused.json"),
                                     "--frame-state-trace"])
    with pytest.raises(SystemExit):
        main()
