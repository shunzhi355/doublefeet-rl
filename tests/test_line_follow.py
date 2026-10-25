import math

import pytest
import torch

from doublefeet_rl.arena import SPEC
from doublefeet_rl.navigation import centerline_distance, sample_centerline, track_projection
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


def test_arc_coordinate_round_trip_and_wrap():
    distance = torch.linspace(0, SPEC.centerline_length, 1001)
    xy, _ = sample_centerline(distance)
    actual = centerline_distance(xy)
    error = (
        torch.remainder(actual - distance + SPEC.centerline_length / 2, SPEC.centerline_length)
        - SPEC.centerline_length / 2
    )
    assert error.abs().max() < 2e-6


def image(lines=(30, 80, 130), batch=1):
    rgb = torch.full((batch, 120, 160, 3), 240, dtype=torch.uint8)
    for x in lines:
        rgb[:, :, x - 1 : x + 2] = 10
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
    assert steering_from_image(torch.tensor([1.0]), torch.tensor([-1.0])).item() == -0.25
    tracker.reset([0])
    assert not tracker.last_valid[0].any()
    assert tracker.last_valid[1].all()


def test_curve_yaw_matches_clockwise_track():
    xy, yaw = sample_centerline(torch.tensor([SPEC.straight_length + math.pi * 0.77 / 2]))
    assert xy[0, 0].item() == pytest.approx(1.38)
    assert yaw.item() == pytest.approx(-math.pi / 2)


def test_association_gate_preserves_line_identity_through_missing_far_roi():
    tracker = LineTracker(1, "cpu", max_frame_jump=0.20)
    rgb = torch.full((1, 120, 160, 3), 240, dtype=torch.uint8)
    for row, target, neighbour in [(93, 80, 20), (69, 100, 30), (45, 130, 40)]:
        rgb[:, row - 1:row + 2, target - 1:target + 2] = 10
        rgb[:, row - 1:row + 2, neighbour - 1:neighbour + 2] = 10
    assert tracker.detect(rgb)[4].all()
    original = tracker.previous.clone()
    missing = rgb.clone()
    missing[:, 44:47, 129:132] = 240
    for _ in range(3):
        result = tracker.detect(missing)
        assert result[4].tolist() == [[True, True, False]]
        assert result[2].item() == pytest.approx(2 / 3)
        assert tracker.previous[0, 2] == original[0, 2]
        assert tracker.has_track.all()
    assert tracker.detect(rgb)[4].all()
    tracker.reset([0])
    assert not tracker.has_track.any()


def test_association_gate_allows_small_motion_but_does_not_reacquire_adjacent_line():
    tracker = LineTracker(1, "cpu", max_frame_jump=0.2)
    tracker.detect(image((80,)))
    assert tracker.detect(image((88,)))[4].all()
    assert not tracker.detect(image((120,)))[4].any()
    assert not tracker.detect(image((120,)))[4].any()
    tracker.reset([0])
    assert tracker.detect(image((120,)))[4].all()
    with pytest.raises(ValueError):
        LineTracker(1, "cpu", max_frame_jump=0)


def roi_image(segments):
    rgb = torch.full((1, 120, 160, 3), 240, dtype=torch.uint8)
    for row, columns in zip((93, 69, 45), segments, strict=True):
        for x in columns:
            rgb[:, row - 1:row + 2, x - 1:x + 2] = 10
    return rgb


def test_far_spatial_association_recovers_from_crossing_stripe():
    legacy = LineTracker(1, 'cpu', max_frame_jump=0.2)
    guarded = LineTracker(1, 'cpu', max_frame_jump=0.2, far_consistency_gate=0.35)
    initial = roi_image(((94,), (100,), (100,)))
    for tracker in (legacy, guarded):
        assert tracker.detect(initial)[4].all()
    crossing = roi_image(((100,), (114,), (96, 133)))
    old = legacy.detect(crossing)
    new = guarded.detect(crossing)
    assert old[3][0, 2] > old[3][0, 1]  # latched to crossing, opposite direction
    assert new[4].all()
    assert new[3][0, 2] < new[3][0, 1] < new[3][0, 0]
    assert new[3][0, 2].item() == pytest.approx(1 - 2 * 133 / 159)


def test_far_guard_uses_two_current_anchors_and_preserves_missing_roi_gate():
    guarded = LineTracker(1, 'cpu', max_frame_jump=0.2, far_consistency_gate=0.35)
    guarded.detect(roi_image(((80,), (100,), (130,))))
    # One trusted near ROI is insufficient to associate a neighbouring far line.
    result = guarded.detect(roi_image(((80,), (), (40,))))
    assert result[4].tolist() == [[True, False, False]]
    # Both anchors predict far outside FOV; don't substitute the visible neighbour.
    guarded.reset([0])
    result = guarded.detect(roi_image(((110,), (145,), (45,))))
    assert result[4].tolist() == [[True, True, False]]
    assert result[2].item() == pytest.approx(2 / 3)


@pytest.mark.parametrize('gate', [0, -1, 0.7, float('nan'), float('inf')])
def test_invalid_far_consistency_gate_rejected(gate):
    with pytest.raises(ValueError):
        LineTracker(1, 'cpu', far_consistency_gate=gate)


def test_far_consistency_requires_three_ordered_rows():
    with pytest.raises(ValueError):
        LineTracker(1, 'cpu', rows=(.3, .5, .7), far_consistency_gate=.35)
    with pytest.raises(ValueError):
        LineTracker(1, 'cpu', rows=(.7, .3), far_consistency_gate=.35)


def crossing_image(center):
    rgb = image((100,))
    for row in range(120):
        x = round(center + 3 * (row - 69))
        if -4 < x < 164:
            # A shallow stripe has a larger horizontal run than the vertical
            # target at the same physical stroke width (about 3px normal to it).
            rgb[:, row, max(0, x - 4):min(160, x + 5)] = 10
    return rgb


def test_direction_filter_preserves_identity_through_moving_crossing_stripe():
    guarded = LineTracker(1, 'cpu', max_frame_jump=.2, far_consistency_gate=.35,
                          direction_filter=True)
    expected = 1 - 200 / 159
    for center in range(188, -52, -4):
        rgb = crossing_image(center)
        new = guarded.detect(rgb)
        assert new[4].sum() >= 2
        assert (new[3] - expected).abs()[new[4]].max() < .1


def test_direction_filter_recovers_middle_centroid_biased_at_intersection():
    legacy = LineTracker(1, 'cpu', max_frame_jump=.2, far_consistency_gate=.35)
    guarded = LineTracker(1, 'cpu', max_frame_jump=.2, far_consistency_gate=.35,
                          direction_filter=True)
    expected = 1 - 200 / 159
    for tracker in (legacy, guarded):
        tracker.detect(image((100,)))
        # A merged segment at the junction biased the previous centroid 5px.
        # Both trackers see identical state and RGB; do not reset line identity.
        tracker.previous[0, 1] = 1 - 190 / 159
    wrong = False
    for center in (92, 88, 84, 80):
        old, new = legacy.detect(crossing_image(center)), guarded.detect(crossing_image(center))
        wrong |= abs(float(old[3][0, 1]) - expected) > .15
        assert new[4].sum() >= 2
        assert (new[3] - expected).abs()[new[4]].max() < .1
    assert wrong  # original temporal association follows the crossing branch


def test_direction_filter_allows_perspective_steepening_of_the_far_curve():
    rgb = torch.full((1, 120, 160, 3), 240, dtype=torch.uint8)
    for row in range(120):
        distance = 93 - row
        x = round(80 + .25 * distance + .013 * distance**2)
        if 1 <= x < 159:
            rgb[:, row, x - 1:x + 2] = 10
    tracker = LineTracker(1, 'cpu', max_frame_jump=.2, far_consistency_gate=.35,
                          direction_filter=True)
    result = tracker.detect(rgb)
    assert result[4].all()
    assert result[3][0, 2] < result[3][0, 1] < result[3][0, 0]


def test_direction_filter_does_not_match_distant_witnesses_or_blank_images():
    tracker = LineTracker(1, 'cpu', direction_filter=True)
    isolated = roi_image(((80,), (80,), (80,)))
    assert not tracker.detect(isolated)[4].any()  # no vertical continuation
    for value in (0, 240):
        result = tracker.detect(torch.full((1, 120, 160, 3), value, dtype=torch.uint8))
        assert result[2].item() == 0 and torch.isfinite(result[0]).all()


@pytest.mark.parametrize('enabled', ['True', 1, None])
def test_direction_filter_requires_explicit_boolean(enabled):
    with pytest.raises(ValueError, match='bool'):
        LineTracker(1, 'cpu', direction_filter=enabled)


def test_direction_filter_validates_image_geometry():
    with pytest.raises(ValueError, match='descending'):
        LineTracker(1, 'cpu', rows=(.3, .7), direction_filter=True)
    tracker = LineTracker(1, 'cpu', direction_filter=True)
    with pytest.raises(ValueError, match='dimensions'):
        tracker.detect(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
