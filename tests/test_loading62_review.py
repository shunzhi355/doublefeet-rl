import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "loading62_review",
    Path(__file__).resolve().parents[1] / "releases/analysis/loading62_review.py",
)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def sample_trace():
    return dict(
        active=torch.ones(600, 2, dtype=torch.bool),
        normal_force=torch.ones(600, 2, 3),
        joint_velocity=torch.ones(600, 2, 2),
        motor_effort=torch.ones(600, 2, 2),
    )


def test_separate_startup_peaks_and_keep_global_peak():
    trace = sample_trace()
    trace["normal_force"][100, 0, 0] = 10
    trace["normal_force"][550, 0, 1] = 20
    rows = review.per_environment_peaks(trace)
    windows = rows[0]["windows"]
    assert rows[0]["index"] == 0 and rows[1]["index"] == 1
    assert windows["all_first_episode"]["normal_force"]["peak"] == 20
    assert windows["startup_first1s"]["normal_force"]["peak"] == 10
    assert windows["after_first1s"]["normal_force"]["peak"] == 20
    assert windows["startup_first1s"]["samples"] == 500
    assert windows["after_first1s"]["samples"] == 100


def test_last_active_sample_included_but_later_resets_excluded():
    trace = sample_trace()
    trace["active"][510:, 1] = False
    trace["joint_velocity"][509, 1, 0] = -12
    trace["joint_velocity"][510:, 1] = 999
    windows = review.per_environment_peaks(trace)[1]["windows"]
    assert windows["all_first_episode"]["joint_velocity"]["peak"] == 12
    assert windows["after_first1s"]["joint_velocity"]["peak"] == 12
    assert windows["after_first1s"]["samples"] == 10
    assert windows["all_first_episode"]["samples"] == 510


def test_empty_later_window_explicit_not_silently_omitted():
    trace = sample_trace()
    trace["active"][400:, 0] = False
    windows = review.per_environment_peaks(trace)[0]["windows"]
    assert windows["all_first_episode"]["samples"] == 400
    assert windows["after_first1s"]["samples"] == 0
    assert all(
        windows["after_first1s"][key] is None
        for key in ("normal_force", "joint_velocity", "motor_effort")
    )
