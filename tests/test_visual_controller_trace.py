from types import SimpleNamespace

import torch
from tools.visual_controller_trace import CONTROLLER_WIDTHS, controller_snapshot

from doublefeet_rl.visual_integral import VisualIntegral
from doublefeet_rl.visual_servo import BodyYawCorrection


def test_snapshot_reads_existing_buffers_without_sensors_updates_or_rng():
    line = SimpleNamespace(command=torch.zeros(2, 3), confidence=torch.ones(2),
        age=torch.ones(2), ground_target_xy=torch.ones(2, 2),
        ground_target_valid=torch.ones(2, dtype=torch.bool), visual_error=torch.full((2,), .02),
        visual_error_valid=torch.ones(2, dtype=torch.bool), heading_yaw_rate=torch.zeros(2),
        body_yaw_target=torch.zeros(2), heading_pitch_rate=torch.zeros(2),
        heading_gravity=torch.zeros(2, 3), heading_conversion_valid=torch.ones(2, dtype=torch.bool),
        visual_integrator=VisualIntegral(2, "cpu"), heading_filter=BodyYawCorrection(2, "cpu"))
    line.visual_integrator.filtered_error[:] = .02
    line.visual_integrator.bias[:] = .01
    line.heading_filter.correction[:] = .015
    before = {k: v.clone() for k, v in vars(line).items() if isinstance(v, torch.Tensor)}
    rng = torch.get_rng_state().clone()
    result = controller_snapshot(line)
    assert set(result) == set(CONTROLLER_WIDTHS)
    assert torch.equal(result['control_integral_state'], torch.tensor([[.02, .01]]*2))
    assert torch.equal(result['control_body_correction'], torch.full((2,), .015))
    assert all(torch.equal(getattr(line, k), v) for k, v in before.items())
    assert torch.equal(rng, torch.get_rng_state())
    line.visual_integrator = line.heading_filter = None
    result = controller_snapshot(line)
    assert not result['control_integral_state'].any()
    assert not result['control_body_correction'].any()
