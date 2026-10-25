import torch
from tools.analyze_physics_impacts import describe_windows


def test_windows_preserve_startup_peak_and_censor_later_resets():
    trace = {
        "active": torch.tensor([[True, True], [True, True], [False, True], [False, True]]),
        "normal_force": torch.tensor(
            [[[100.0], [10.0]], [[20.0], [10.0]], [[999.0], [30.0]], [[999.0], [10.0]]]
        ),
        "joint_velocity": torch.zeros(4, 2, 1),
        "motor_effort": torch.ones(4, 2, 1),
    }
    result = describe_windows(trace, [0], 0.5)
    assert result["all_first_episode_samples"]["normal_force"]["absolute_peak"] == 100
    assert result["startup_first1s"]["normal_force"]["absolute_peak"] == 100
    assert result["after_first1s"]["normal_force"]["absolute_peak"] == 30
    assert result["after_first1s"]["physics_samples_per_environment"] == [0, 2]
    assert result["largest_force_sample_location"] == {
        "time_s": 0.5,
        "environment": 0,
        "sensor_index": 0,
    }
