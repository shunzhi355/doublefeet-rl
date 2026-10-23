import math

import pytest
import torch

from doublefeet_rl.arena import SPEC
from doublefeet_rl.navigation import sample_centerline, track_projection
from doublefeet_rl.vision import LineTracker, steering_from_image


def test_track_parameterization_matches_projection_and_direction():
    s = torch.linspace(0, SPEC.centerline_length, 1001)
    xy, yaw = sample_centerline(s)
    point, tangent, error = track_projection(xy)
    assert torch.allclose(xy, point, atol=1e-6)
    assert error.abs().max() < 1e-6
    assert torch.allclose(tangent, torch.stack((yaw.cos(), yaw.sin()), -1), atol=2e-6)
    assert torch.allclose(xy[0], xy[-1], atol=1e-6)
    ahead, _ = sample_centerline(s + 1e-4)
    assert ((ahead - xy) * tangent).sum(-1).min() > 0


def test_projection_handles_medial_axis_without_nan():
    point, tangent, error = track_projection(torch.zeros(3, 2))
    assert torch.isfinite(point).all() and torch.isfinite(tangent).all()
    assert torch.allclose(tangent, torch.tensor([[1.0, 0.0]]).expand(3, -1))
    assert torch.allclose(error, torch.full((3,), -SPEC.center_radius))


def image(lines=(30, 80, 130), batch=1):
    rgb = torch.full((batch, 120, 160, 3), 240, dtype=torch.uint8)
    for x in lines:
        rgb[:, :, x - 1:x + 2] = 10
    return rgb


def test_tracker_selects_middle_line_not_largest_outer_region():
    tracker = LineTracker(1, "cpu")
    rgb = image()
    rgb[:, :, 20:40] = 10
    near, far, confidence, _, _ = tracker.detect(rgb)
    assert near.abs().item() < 0.03
    assert far.abs().item() < 0.03
    assert confidence.item() == 1


def test_crossing_stripe_rejects_only_affected_roi():
    tracker = LineTracker(1, "cpu")
    tracker.detect(image())
    rgb = image()
    rgb[:, 67:73] = 10
    near, far, confidence, _, valid = tracker.detect(rgb)
    assert confidence.item() == pytest.approx(2 / 3)
    assert valid.tolist() == [[True, False, True]]
    assert max(near.abs().item(), far.abs().item()) < 0.03


def test_blank_and_all_black_are_lost_not_perfectly_centered():
    for value in (0, 240):
        tracker = LineTracker(2, "cpu")
        result = tracker.detect(torch.full((2, 120, 160, 3), value, dtype=torch.uint8))
        assert result[2].sum() == 0
        assert torch.isfinite(result[0]).all()


def test_steering_sign_and_saturation():
    tracker = LineTracker(2, "cpu")
    rgb = torch.cat((image((60,)), image((100,))))
    near, far, confidence, _, _ = tracker.detect(rgb)
    assert confidence.min() == 1
    yaw = steering_from_image(near, far)
    assert yaw[0] > 0 and yaw[1] < 0
    assert steering_from_image(torch.tensor([1.]), torch.tensor([-1.])).item() == -0.25
    tracker.reset([0])
    assert not tracker.last_valid[0].any()
    assert tracker.last_valid[1].all()


def test_curve_yaw_matches_clockwise_track():
    xy, yaw = sample_centerline(torch.tensor([SPEC.straight_length + math.pi * 0.77 / 2]))
    assert xy[0, 0].item() == pytest.approx(1.38)
    assert yaw.item() == pytest.approx(-math.pi / 2)
