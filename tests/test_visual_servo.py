import math

import pytest
import torch

from doublefeet_rl.visual_servo import ground_target, pursuit_yaw

K = torch.tensor([[160 / 1.5, 0.0, 80.0], [0.0, 160 / 1.5, 60.0], [0.0, 0.0, 1.0]])
MOUNT = (0.05, 0.0, 0.07)
PITCH = math.radians(40)
Q = (0.0, math.sin(PITCH / 2), 0.0, math.cos(PITCH / 2))
HEIGHT = 0.181


def image_of(point_body):
    """Independent matrix projection, inverse of the calibration under test."""
    rotation = torch.tensor(
        [[math.cos(PITCH), 0, math.sin(PITCH)], [0, 1, 0],
         [-math.sin(PITCH), 0, math.cos(PITCH)]]
    )
    cam = (point_body - torch.tensor(MOUNT)) @ rotation
    u = K[0, 2] - K[0, 0] * cam[:, 1] / cam[:, 0]
    v = K[1, 2] - K[1, 1] * cam[:, 2] / cam[:, 0]
    return 1 - 2 * u / 159, v


def test_projection_recovers_forward_and_lateral_metres_not_pixel_slope():
    points = torch.tensor([[0.45, 0, -HEIGHT], [0.45, 0.06, -HEIGHT], [0.45, -0.06, -HEIGHT]])
    offset, row = image_of(points)
    xy, valid = ground_target(offset, row, 160, K, torch.tensor([[0.0, 0, -1]]).expand(3, -1),
                              MOUNT, Q, HEIGHT)
    assert valid.all()
    torch.testing.assert_close(xy, points[:, :2], atol=1e-6, rtol=1e-6)
    yaw = pursuit_yaw(xy, 0.06, 0.12)
    assert yaw[0].abs() < 1e-7 and yaw[1] > 0 and yaw[2] < 0


@pytest.mark.parametrize("roll,pitch", [(0.15, 0), (-0.15, 0), (0, 0.10), (0.12, -0.08)])
def test_ahrs_gravity_compensates_body_roll_and_pitch(roll, pitch):
    rx = torch.tensor([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)],
                       [0, math.sin(roll), math.cos(roll)]])
    ry = torch.tensor([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0],
                       [-math.sin(pitch), 0, math.cos(pitch)]])
    rotation = ry @ rx
    world_target = torch.tensor([[0.45, 0.04, -HEIGHT]])
    body_target = world_target @ rotation
    gravity = torch.tensor([[0.0, 0, -1]]) @ rotation
    offset, row = image_of(body_target)
    xy, valid = ground_target(offset, row, 160, K, gravity, MOUNT, Q, HEIGHT)
    assert valid.all()
    # The gravity-level heading is the horizontal projection of body +X.
    torch.testing.assert_close(xy, world_target[:, :2], atol=1e-6, rtol=1e-6)


def test_circle_curvature_and_mirror_symmetry_without_map_input():
    radius, x = 0.77, 0.45
    y = radius - math.sqrt(radius**2 - x**2)
    target = torch.tensor([[x, y], [x, -y]])
    yaw = pursuit_yaw(target, 0.06, 0.12)
    torch.testing.assert_close(yaw, torch.tensor([0.06 / radius, -0.06 / radius]))
    assert pursuit_yaw(target, 0.0, 0.12).abs().max() == 0
    assert pursuit_yaw(target, 1.0, 0.12).abs().max().item() == pytest.approx(0.12)
    torch.testing.assert_close(pursuit_yaw(target, 0.06, 0.12, gain=1.1), yaw * 1.1)


@pytest.mark.parametrize("fault", ["upward", "zero_gravity", "nan", "bad_focal", "behind"])
def test_invalid_geometry_is_not_a_valid_straight_command(fault):
    offset, row = image_of(torch.tensor([[0.45, 0.02, -HEIGHT]]))
    gravity, intrinsic, quat = torch.tensor([[0.0, 0, -1]]), K.clone(), Q
    if fault == "upward":
        quat = (0.0, -math.sin(PITCH / 2), 0.0, math.cos(PITCH / 2))
    elif fault == "zero_gravity":
        gravity.zero_()
    elif fault == "nan":
        offset[:] = float("nan")
    elif fault == "bad_focal":
        intrinsic[0, 0] = 0
    else:
        row[:] = 10000
    xy, valid = ground_target(offset, row, 160, intrinsic, gravity, MOUNT, quat, HEIGHT)
    assert not valid.any()
    assert torch.isfinite(xy).all() and xy.count_nonzero() == 0


def test_invalid_static_configuration_rejected():
    with pytest.raises(ValueError):
        ground_target(torch.zeros(1), 45, 160, K, torch.tensor([[0, 0, -1.0]]), MOUNT, Q, 0)
    with pytest.raises(ValueError):
        pursuit_yaw(torch.zeros(1, 2), 0.06, 0)
    with pytest.raises(ValueError):
        pursuit_yaw(torch.zeros(1, 2), 0.06, 0.12, gain=0)
