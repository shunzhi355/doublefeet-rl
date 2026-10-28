import importlib.util
from types import SimpleNamespace

import pytest
import torch

from doublefeet_rl.visual_integral import VisualIntegral, circle_line_error
from doublefeet_rl.visual_servo import ground_target, heading_to_body_yaw, pursuit_yaw


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_circle_offsets_have_correct_sign_for_both_turn_directions(dtype):
    x = torch.tensor([.15, .25, .44], dtype=dtype)
    points, expected = [], []
    for radius in (.52, .77, 1.02):
        for direction in (-1, 1):
            for offset in (-.05, 0., .04):
                y = direction*(radius-torch.sqrt(radius**2-x*x))+offset
                points.append(torch.stack((x, y), -1))
                expected.append(offset)
    points = torch.stack(points)
    original, rng = points.clone(), torch.get_rng_state().clone()
    error, valid = circle_line_error(points, torch.ones(points.shape[:2], dtype=torch.bool))
    assert valid.all()
    torch.testing.assert_close(error, torch.tensor(expected, dtype=dtype), atol=2e-6, rtol=0)
    assert torch.equal(original, points) and torch.equal(rng, torch.get_rng_state())


def test_straight_line_fallback_and_invalid_or_ambiguous_geometry():
    x = torch.tensor([.15, .25, .44])
    points = torch.stack((x, .03+.2*x), -1)[None].repeat(5, 1, 1)
    flags = torch.ones(5, 3, dtype=torch.bool)
    flags[1, 2] = False
    points[2, 1, 0] = points[2, 0, 0]
    points[3, 0, 1] = float("nan")
    points[4, :, 1] = .25  # Adjacent lane beyond the offset guard.
    error, valid = circle_line_error(points, flags)
    assert valid.tolist() == [True, False, False, False, False]
    assert abs(float(error[0])-.03/(1.04**.5)) < 1e-6
    assert not error[1:].any() and torch.isfinite(error).all()


def test_integral_is_bounded_freezes_invalid_samples_and_only_resets_selected_worlds():
    state = VisualIntegral(3, "cpu")
    error = torch.tensor([.04, -.04, 0.])
    valid = torch.ones(3, dtype=torch.bool)
    yaw = torch.zeros(3)
    rng = torch.get_rng_state().clone()
    for _ in range(1200):
        state.update(error, valid, yaw, .12, .02)
    torch.testing.assert_close(state.bias, torch.tensor([.03, -.03, 0.]))
    before = state.bias.clone(), state.filtered_error.clone()
    for _ in range(100):
        state.update(torch.full((3,), float("nan")), ~valid, yaw, .12, .02)
    assert torch.equal(state.bias, before[0]) and torch.equal(state.filtered_error, before[1])
    state.reset(torch.tensor([1]))
    assert state.bias[0] == before[0][0] and state.bias[1] == 0
    assert state.filtered_error[1] == 0 and torch.equal(rng, torch.get_rng_state())


def test_saturation_stops_windup_and_allows_unwinding():
    state = VisualIntegral(1, "cpu")
    yes = torch.ones(1, dtype=torch.bool)
    for _ in range(300):
        state.update(torch.tensor([.04]), yes, torch.tensor([.12]), .12, .02)
    assert not state.bias.any()
    state.bias[:] = .02
    state.filtered_error[:] = -.04
    state.update(torch.tensor([-.04]), yes, torch.tensor([.12]), .12, .02)
    assert state.bias[0] < .02


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_command_preserves_legacy_math_and_visual_branch_has_no_map_or_robot_access():
    from doublefeet_rl.tasks.mdp.line_follow import CameraVelocityCommand

    count = 2
    cfg = SimpleNamespace(steering_mode="ground_pursuit", pursuit_use_raw_far=True,
        nominal_base_height_m=.18127281, target_speed=.06, ramp_time_s=1., yaw_limit=.12,
        pursuit_yaw_gain=1.15, linear_accel=.08, yaw_accel=.5,
        pursuit_body_yaw_compensation=False)
    k = torch.tensor([[[106.6667, 0., 80.], [0., 106.6667, 60.], [0., 0., 1.]]]*count)
    q = (0., .3420201433, 0., .9396926208)
    gravity = torch.tensor([[0., 0., -1.]]*count)
    camera = SimpleNamespace(data=SimpleNamespace(
        output={"rgb": SimpleNamespace(torch=torch.zeros(count, 120, 160, 3))},
        intrinsic_matrices=SimpleNamespace(torch=k)), cfg=SimpleNamespace(
            offset=SimpleNamespace(convention="world", pos=(.05, 0., .07), rot=q)))
    # No robot, track, global pose or map object is available to this command.
    env = SimpleNamespace(common_step_counter=0, step_dt=.02, scene={
        "line_camera": camera,
        "ahrs_reference": SimpleNamespace(data=SimpleNamespace(
            projected_gravity_b=SimpleNamespace(torch=gravity))),
    })
    centers = torch.full((count, 3), .1)
    rois = torch.ones(count, 3, dtype=torch.bool)
    tracker = SimpleNamespace(rows=(.78, .58, .38), detect=lambda _: (
        centers[:, 0], centers[:, 2], torch.ones(count), centers, rois))
    state = SimpleNamespace(cfg=cfg, _env=env, tracker=tracker,
        _command=torch.zeros(count, 3), near=torch.zeros(count), far=torch.zeros(count),
        confidence=torch.zeros(count), lost_time=torch.zeros(count), age=torch.zeros(count),
        need_image=torch.ones(count, dtype=torch.bool), ground_target_xy=torch.zeros(count, 2),
        ground_target_valid=torch.zeros(count, dtype=torch.bool),
        pursuit_image_far=torch.zeros(count),
        pursuit_target_pixel=torch.zeros(count),
        visual_error=torch.zeros(count), visual_error_valid=torch.zeros(count, dtype=torch.bool),
        visual_integrator=None)
    rng = torch.get_rng_state().clone()
    point, valid = ground_target(centers[:, 2], 45, 160, k, gravity, (.05, 0., .07), q, .18127281)
    expected_speed = .06*torch.full((count,), .02)
    expected_yaw = pursuit_yaw(point, expected_speed, .12, 1.15).clamp(-.01, .01)
    CameraVelocityCommand._update_command(state)
    torch.testing.assert_close(state._command[:, 0], expected_speed, rtol=0, atol=0)
    torch.testing.assert_close(state._command[:, 2], expected_yaw, rtol=0, atol=0)
    assert torch.equal(state.ground_target_valid, valid)
    state.visual_integrator = VisualIntegral(count, "cpu")
    for tick in range(1, 151):
        env.common_step_counter = tick
        CameraVelocityCommand._update_command(state)
    assert torch.isfinite(state._command).all() and state._command[:, 2].abs().max() <= .12
    assert state.visual_error_valid.all() and torch.equal(rng, torch.get_rng_state())
    env.scene["imu"] = SimpleNamespace(data=SimpleNamespace(
        ang_vel_b=SimpleNamespace(torch=torch.tensor([[0., .5, 0.]]*count))))
    cfg.pursuit_body_yaw_compensation = True
    state.heading_yaw_rate = torch.zeros(count)
    state.body_yaw_target = torch.zeros(count)
    state.heading_pitch_rate = torch.zeros(count)
    state.heading_gravity = torch.zeros(count, 3)
    state.heading_conversion_valid = torch.zeros(count, dtype=torch.bool)
    state.heading_filter = None
    CameraVelocityCommand._update_command(state)
    expected, good = heading_to_body_yaw(
        state.heading_yaw_rate, state.heading_gravity, state.heading_pitch_rate
    )
    torch.testing.assert_close(state.body_yaw_target, expected.clamp(-.12, .12))
    assert good.all() and state.heading_conversion_valid.all()
    assert torch.equal(rng, torch.get_rng_state())
    from doublefeet_rl.visual_servo import BodyYawCorrection

    state.heading_filter = BodyYawCorrection(count, "cpu")
    CameraVelocityCommand._update_command(state)
    assert state.heading_filter.correction.abs().max() <= .03
    assert state.body_yaw_target.abs().max() <= .12
    assert torch.equal(rng, torch.get_rng_state())
    # A shorter pursuit ray must not replace the far ray in the three-ROI
    # integral geometry. The fake scene still has no world/map/robot object.
    for index in (0, 1):
        cfg.pursuit_target_roi = index
        env.common_step_counter = 200+index*2
        CameraVelocityCommand._update_command(state)
        expected_point, expected_valid = ground_target(
            centers[:, index], round(tracker.rows[index]*119), 160, k, gravity,
            (.05, 0., .07), q, .18127281,
        )
        torch.testing.assert_close(state.ground_target_xy, expected_point, rtol=0, atol=0)
        assert torch.equal(state.ground_target_valid, expected_valid)
        all_points, all_valid = [], []
        for j, fraction in enumerate(tracker.rows):
            p, good = ground_target(centers[:, j], round(fraction*119), 160, k, gravity,
                                    (.05, 0., .07), q, .18127281)
            all_points.append(p)
            all_valid.append(good)
        error, good = circle_line_error(torch.stack(all_points, 1),
                                       rois & torch.stack(all_valid, 1))
        torch.testing.assert_close(state.visual_error, error, rtol=0, atol=0)
        assert torch.equal(state.visual_error_valid, good)
        assert torch.equal(rng, torch.get_rng_state())
