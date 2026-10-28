"""Recompute unchanged per-start gates from post-evaluation50Hz buffers."""

import json
import math

import numpy as np
import torch

from doublefeet_rl.arena import SPEC
from doublefeet_rl.evaluation import foot_phase_metrics, line_failures, stage_failures


def compare_metrics(actual, expected, path="metric"):
    """Tolerance is for stored six-decimal floats only; failure decisions remain exact."""
    if isinstance(actual, dict):
        assert set(actual) == set(expected), path
        return max(
            (compare_metrics(actual[k], expected[k], path + "/" + k) for k in actual), default=0.0
        )
    if isinstance(actual, list):
        assert len(actual) == len(expected), path
        return max(
            (compare_metrics(a, b, path) for a, b in zip(actual, expected, strict=True)),
            default=0.0,
        )
    if isinstance(actual, (bool, str)) or actual is None:
        assert actual == expected, path
        return 0.0
    assert math.isfinite(actual) and math.isfinite(expected), path
    error = abs(actual - expected)
    assert error <= 1.1e-6, (path, actual, expected, error)
    return error


def load_trace(stream, report):
    with np.load(stream, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata_utf8"].tobytes())
        assert meta["step_dt_s"] == 0.02 and meta["schema_version"] == 1
        assert all(report[k] == value for k, value in meta["evaluation"].items())
        data = {k: archive[k].copy() for k in meta["arrays"]}
    for name, value in data.items():
        assert list(value.shape) == meta["arrays"][name]["shape"]
        assert str(value.dtype) == meta["arrays"][name]["dtype"]
        assert np.isfinite(value).all()
    return {k: torch.from_numpy(v) for k, v in data.items()}


def recompute(case, report, data):
    mask, active = data["quality_mask"], data["first_active"]
    n = case["num_envs"]
    assert active.dtype == mask.dtype == torch.bool
    assert active.ndim == 2 and active.shape[1] == n
    assert 0 < len(active) <= round(case["seconds"] / 0.02)
    # The evaluator excludes termination/reset samples; it never returns to a later episode.
    assert not ((~active[:-1]) & active[1:]).any()
    expected_mask = active & (
        (torch.arange(len(active), dtype=torch.float64) + 1)[:, None] * 0.02 > 1.0
    )
    assert torch.equal(mask, expected_mask)
    survivors = [not reasons for reasons in report["first_episode_failures"]]
    assert len(survivors) == n and sum(survivors) == report["survivors"]
    for i, survived in enumerate(survivors):
        duration = case["seconds"] if survived else (int(active[:, i].sum()) + 1) * 0.02
        assert abs(duration - report["first_episode_seconds"][i]) < 2e-5
        if survived:
            assert len(active) == round(case["seconds"] / 0.02) and active[:, i].all()
    assert active.any(), "No active first-episode samples"
    target_step = float(data["target_delta"][active].abs().max())
    assert abs(target_step - report["max_applied_target_step_rad"]) < 1e-8
    target_rate_pass = target_step <= 2 * 0.02 + 1e-5
    assert target_rate_pass == report["target_rate_pass"]
    rows, maximum = [], 0.0
    for i, original in enumerate(report["per_environment"]):
        assert original["index"] == i
        if not mask[:, i].any():
            empty = dict(index=i, stage_failures=["no_samples"], line_failures=["no_samples"])
            assert original == empty
            rows.append(empty)
            continue
        s = {k: v[:, i][mask[:, i]] for k, v in data.items()}
        contact = s["contact"].float()

        def number(x):
            return round(float(x), 6)

        metrics = dict(
            index=i,
            mean_speed_m_s=number(s["speed"].mean()),
            mean_command_speed_m_s=number((s["speed"] - s["speed_error"]).mean()),
            speed_rmse_m_s=number(s["speed_error"].square().mean().sqrt()),
            yaw_rate_rmse_rad_s=number(s["yaw_error"].square().mean().sqrt()),
            mean_yaw_rate_rad_s=number(s["yaw_rate"].mean()),
            mean_command_yaw_rate_rad_s=number((s["yaw_rate"] - s["yaw_error"]).mean()),
            feet_phase=foot_phase_metrics(
                s["contact"], s["desired_contact"], s["foot_height"], s["minimum_clearance"]
            ),
            cross_track_mean_m=number(s["cross_track"].mean()),
            cross_track_signed_mean_m=number(s["cross_track_signed"].mean()),
            cross_track_p95_m=number(s["cross_track"].quantile(0.95)),
            raw_clip_fraction=number((s["raw"].abs() >= 1).float().mean()),
            joint_clip_fractions=(s["raw"].abs() >= 1).float().mean(0).tolist(),
            contact_reference_slip_m_s=number(
                (s["slip"] * contact).sum() / contact.sum().clamp_min(1)
            ),
            foot_contact_slip_m_s=(
                (s["slip"] * contact).sum(0) / contact.sum(0).clamp_min(1)
            ).tolist(),
            contact_phase_agreement=number(
                ((s["desired_contact"] >= 0.5) == s["contact"]).float().mean()
            ),
            target_rate_pass=target_rate_pass,
        )
        maximum = max(maximum, compare_metrics(metrics, {k: original[k] for k in metrics}))
        common = dict(survived=survivors[i], seconds=case["seconds"])
        metrics["stage_failures"] = stage_failures(metrics, **common)
        metrics["line_failures"] = (
            line_failures(
                metrics,
                progress_m=report["forward_progress_m"][i],
                lap_length=SPEC.centerline_length,
                **common,
            )
            if "LineFollow" in case["task"]
            else ["not_line_task"]
        )
        assert metrics["stage_failures"] == original["stage_failures"]
        assert metrics["line_failures"] == original["line_failures"]
        rows.append(metrics)
    if "LineFollow" in case["task"]:
        assert [
            math.floor(v / SPEC.centerline_length) for v in report["forward_progress_m"]
        ] == report["full_laps"]
    return rows, maximum
