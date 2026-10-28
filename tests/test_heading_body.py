import math

import pytest
import torch

from doublefeet_rl.visual_servo import BodyYawCorrection, heading_to_body_yaw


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


def test_filtered_coupling_preserves_slow_bias_and_rejects_one_hz_gait_component():
    state = BodyYawCorrection(1, "cpu", filter_s=1., limit=.03)
    heading = torch.tensor([-.06])
    valid = torch.ones(1, dtype=torch.bool)
    rng = torch.get_rng_state().clone()
    output = []
    for tick in range(3000):
        correction = .015+.06*math.sin(2*math.pi*tick*.02)
        result = state.update(heading, heading+correction, valid, .02)
        if tick >= 2500:
            output.append(float(result-heading))
    values = torch.tensor(output)
    assert abs(float(values.mean())-.015) < 1e-6
    assert float(values.std()) < .008  # Unfiltered standard deviation is about .0424.
    assert values.abs().max() <= .03 and torch.equal(rng, torch.get_rng_state())


def test_correction_limits_invalid_hold_immediate_heading_and_subset_reset():
    state = BodyYawCorrection(2, "cpu", filter_s=1., limit=.03)
    valid = torch.ones(2, dtype=torch.bool)
    for _ in range(200):
        state.update(torch.zeros(2), torch.tensor([1., -1.]), valid, .02)
    torch.testing.assert_close(state.correction, torch.tensor([.03, -.03]))
    before = state.correction.clone()
    result = state.update(torch.tensor([.1, -.1]), torch.full((2,), float('nan')), valid, .02)
    assert torch.equal(result, torch.tensor([.1, -.1])) and torch.equal(before, state.correction)
    # The pursuit request itself is not low-pass filtered.
    result = state.update(torch.tensor([.04, -.04]), torch.tensor([.07, -.07]), valid, .02)
    torch.testing.assert_close(result, torch.tensor([.07, -.07]))
    state.reset(torch.tensor([1]))
    assert state.correction[0] == .03 and state.correction[1] == 0
    with pytest.raises(ValueError):
        state.update(torch.zeros(2), torch.zeros(2), valid, 0)
    with pytest.raises(ValueError):
        BodyYawCorrection(2, "cpu", filter_s=float('nan'))
