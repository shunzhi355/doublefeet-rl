import pytest
import torch
from tools.probe_physics_impacts import trace_summary


def test_physics_summary_censors_resets_but_retains_first_failure_and_startup():
    trace = {
        "active": torch.tensor([[True, True], [False, True], [False, True]]),
        "normal_force": torch.tensor(
            [
                [[7.0, 2.0, 0.0], [1.0, 3.0, 1.0]],
                [[999.0, 999.0, 999.0], [2.0, 4.0, 1.0]],
                [[999.0, 999.0, 999.0], [3.0, 2.0, 2.0]],
            ]
        ),
        "joint_velocity": torch.tensor([[[-5.0], [1.0]], [[999.0], [2.0]], [[999.0], [3.0]]]),
        "motor_effort": torch.tensor([[[-1.0], [0.0]], [[999.0], [0.5]], [[999.0], [0.3]]]),
    }
    result = trace_summary(trace, [0, 1], 0.002)
    assert result["physics_samples_per_environment"] == [1, 3]
    assert result["normal_force"]["absolute_peak"] == 7
    assert result["joint_velocity"]["absolute_peak"] == 5
    assert result["motor_effort"]["absolute_peak"] == 1
    assert result["nonfoot_net_normal_force_peak_N"] == 2
    trace["normal_force"][0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        trace_summary(trace, [0, 1], 0.002)
