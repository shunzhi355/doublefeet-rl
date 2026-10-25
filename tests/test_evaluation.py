import math

import pytest

from doublefeet_rl.evaluation import (
    contact_speed_metrics,
    foot_phase_metrics,
    line_failures,
    stage_failures,
)


def test_support_speed_diagnostic_partition_and_empty_groups():
    import torch

    speeds = torch.tensor([0.0, 0.0, 0.06, 0.08])
    contacts = torch.tensor([[True, True], [True, True], [True, False], [False, True]])
    report = contact_speed_metrics(speeds, speeds - 0.06, contacts)
    assert report["both"]["fraction"] == 0.5
    assert report["both"]["mean_speed_m_s"] == 0
    assert report["both"]["speed_rmse_m_s"] == pytest.approx(0.06)
    assert report["right_only"]["mean_speed_m_s"] == pytest.approx(0.06)
    assert report["left_only"]["speed_std_m_s"] == 0
    assert report["neither"]["samples"] == 0
    assert report["neither"]["mean_speed_m_s"] is None
    assert sum(x["fraction"] for x in report.values()) == 1
    assert sum(
        (x["mean_speed_m_s"] or 0) * x["fraction"] for x in report.values()
    ) == pytest.approx(float(speeds.mean()))
    empty = contact_speed_metrics(speeds[:0], speeds[:0], contacts[:0])
    assert all(x["samples"] == 0 and x["speed_std_m_s"] is None for x in empty.values())
    with pytest.raises(ValueError):
        contact_speed_metrics(speeds, speeds, contacts[:, 0])


def good_metrics():
    return {
        "mean_speed_m_s": 0.06,
        "mean_command_speed_m_s": 0.06,
        "speed_rmse_m_s": 0.01,
        "yaw_rate_rmse_rad_s": 0.01,
        "mean_yaw_rate_rad_s": -0.08,
        "mean_command_yaw_rate_rad_s": -0.08,
        "raw_clip_fraction": 0.01,
        "contact_reference_slip_m_s": 0.005,
        "contact_phase_agreement": 0.9,
        "target_rate_pass": True,
        "joint_clip_fractions": [0.01] * 10,
        "foot_contact_slip_m_s": [0.005] * 2,
        "cross_track_mean_m": 0.01,
        "cross_track_p95_m": 0.03,
        "feet_phase": [
            {
                "swing_unloaded_fraction": 0.8,
                "stance_loaded_fraction": 0.95,
                "swing_clear_fraction": 0.8,
            },
            {
                "swing_unloaded_fraction": 0.8,
                "stance_loaded_fraction": 0.95,
                "swing_clear_fraction": 0.8,
            },
        ],
    }


def test_standing_still_cannot_pass_low_speed_stage_by_rmse_alone():
    metrics = good_metrics() | {
        "mean_speed_m_s": 0.0,
        "mean_command_speed_m_s": 0.03,
        "speed_rmse_m_s": 0.03,
    }
    assert "mean_speed_tracking" in stage_failures(metrics, survived=True, seconds=30)


def test_overall_clip_mean_cannot_hide_a_stuck_joint():
    metrics = good_metrics() | {
        "joint_clip_fractions": [0.4] + [0.0] * 9,
        "raw_clip_fraction": 0.04,
    }
    assert "individual_joint_saturation" in stage_failures(metrics, survived=True, seconds=30)


def test_one_sliding_foot_is_not_hidden_by_mean():
    metrics = good_metrics() | {
        "foot_contact_slip_m_s": [0.025, 0.0],
        "contact_reference_slip_m_s": 0.0125,
    }
    assert "individual_foot_slip" in stage_failures(metrics, survived=True, seconds=30)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_cannot_pass(value):
    metrics = good_metrics() | {"speed_rmse_m_s": value}
    assert stage_failures(metrics, survived=True, seconds=150)


def test_short_and_failed_runs_do_not_pass_even_with_good_motion_metrics():
    assert "less_than_30_seconds" in stage_failures(good_metrics(), survived=True, seconds=5)
    assert "first_episode_failed" in stage_failures(good_metrics(), survived=False, seconds=150)


def test_full_run_numeric_gate_needs_actual_progress():
    kwargs = {"survived": True, "seconds": 150, "lap_length": 7.278}
    assert "no_complete_lap" in line_failures(good_metrics(), progress_m=0.5, **kwargs)
    assert line_failures(good_metrics(), progress_m=7.4, **kwargs) == []


def test_stance_dominated_agreement_cannot_hide_missing_swing():
    metrics = good_metrics()
    metrics["feet_phase"][0]["swing_unloaded_fraction"] = 0.2
    assert "swing_unloaded_fraction" in stage_failures(metrics, survived=True, seconds=30)


def test_straight_motion_cannot_pass_a_turn_command():
    metrics = good_metrics() | {"mean_yaw_rate_rad_s": 0.0}
    assert "mean_yaw_tracking" in stage_failures(metrics, survived=True, seconds=30)


def test_raised_center_with_grounded_edge_cannot_pass_swing_clearance():
    metrics = good_metrics()
    metrics["feet_phase"][0]["swing_clear_fraction"] = 0.0
    assert "swing_clear_fraction" in stage_failures(metrics, survived=True, seconds=30)


def test_phase_metrics_exclude_transition_samples_and_report_missing_phases():
    import torch

    desired = torch.tensor([[1.0, 1.0], [0.0, 1.0], [0.5, 1.0]])
    contact = torch.tensor([[True, True], [False, True], [True, True]])
    height = torch.tensor([[0.0, 0.0], [0.01, 0.0], [0.0, 0.0]])
    right, left = foot_phase_metrics(contact, desired, height)
    assert right["swing_samples"] == right["stance_samples"] == 1
    assert right["swing_unloaded_fraction"] == right["stance_loaded_fraction"] == 1.0
    assert right["swing_reference_height_mean_m"] == pytest.approx(0.01)
    assert left["swing_unloaded_fraction"] is None
    assert left["stance_loaded_fraction"] == 1.0
