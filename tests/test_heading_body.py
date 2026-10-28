import torch

from doublefeet_rl.visual_servo import heading_to_body_yaw


def test_heading_body_mapping_matches_forward_axis_derivative_in_both_frames():
    dtype = torch.float64
    roll = torch.linspace(-.3, .3, 19, dtype=dtype)
    pitch = torch.linspace(.2, -.2, 19, dtype=dtype)
    yaw = torch.linspace(-2., 2., 19, dtype=dtype)
    ones, zeros = torch.ones_like(roll), torch.zeros_like(roll)
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    cy, sy = yaw.cos(), yaw.sin()
    rx = torch.stack((ones, zeros, zeros, zeros, cr, -sr, zeros, sr, cr), -1).reshape(-1, 3, 3)
    ry = torch.stack((cp, zeros, sp, zeros, ones, zeros, -sp, zeros, cp), -1).reshape(-1, 3, 3)
    rz = torch.stack((cy, -sy, zeros, sy, cy, zeros, zeros, zeros, ones), -1).reshape(-1, 3, 3)
    rotation = rz@ry@rx
    omega_body = torch.stack((roll*2, pitch*3, yaw*.04), -1)
    omega_world = (rotation@omega_body[..., None])[..., 0]
    forward = rotation[:, :, 0]
    derivative = torch.linalg.cross(omega_world, forward)
    heading = (forward[:, 0]*derivative[:, 1]-forward[:, 1]*derivative[:, 0])
    heading /= forward[:, :2].square().sum(-1)
    gravity = -rotation[:, 2, :]
    original = gravity.clone()
    body_z, valid = heading_to_body_yaw(heading, gravity, omega_body[:, 1])
    assert valid.all()
    torch.testing.assert_close(body_z, omega_body[:, 2], atol=1e-14, rtol=0)
    assert torch.equal(original, gravity)


def test_flat_body_identity_and_tilt_coupling_compensation_without_world_heading():
    roll = torch.tensor([0., .15, -.15])
    gravity = torch.stack((torch.zeros_like(roll), -roll.sin(), -roll.cos()), -1)
    desired = torch.full((3,), -.08)
    pitch_rate = torch.tensor([.5, .5, .5])
    corrected, valid = heading_to_body_yaw(desired, gravity, pitch_rate)
    assert valid.all() and corrected[0] == desired[0]
    actual_heading = pitch_rate*roll.sin()+corrected*roll.cos()
    torch.testing.assert_close(actual_heading, desired)
    assert corrected[1] < desired[1] and corrected[2] > desired[2]


def test_invalid_gravity_keeps_original_request_and_marks_conversion_invalid():
    desired = torch.tensor([.06, -.08])
    gravity = torch.tensor([[0., 0., 0.], [0., 1., 0.]])
    corrected, valid = heading_to_body_yaw(desired, gravity, torch.ones(2))
    assert not valid.any() and torch.equal(corrected, desired)
