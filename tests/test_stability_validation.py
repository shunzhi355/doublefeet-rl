"""The audit must preserve first-episode failures and the frozen controller."""

import importlib.util
from copy import deepcopy

import pytest
from tools.validate_stability import (
    CHECKPOINT,
    OVERRIDES,
    TASK,
    assess,
    audit_configs,
    cases,
    command,
)


def report_for(case):
    n = case["num_envs"]
    return {
        "task": TASK, "checkpoint": CHECKPOINT, "seed": case["seed"], "num_envs": n,
        "requested_seconds": case["seconds"], "observations_corruption": True,
        "policy_deterministic": True, "overrides": [*OVERRIDES, *case["extra_overrides"]],
        "first_episode_seconds": [case["seconds"]] * n,
        "first_episode_failures": [[] for _ in range(n)],
        "full_laps": [case["minimum_laps"]] * n,
        "per_environment": [{"index": i, "line_failures": []} for i in range(n)],
        "numeric_gate_pass": True,
    }


def test_frozen_suite_has_separate_nominal_long_and_paired_stress_cases():
    plan = cases()
    assert len(plan) == 15
    assert len({c["name"] for c in plan}) == len(plan)
    assert sum(c["num_envs"] for c in plan) == 120
    nominal = [c for c in plan if c["group"] == "nominal"]
    assert len(nominal) == 8 and {c["seed"] for c in nominal} == set(range(1901, 1909))
    long = [c for c in plan if c["group"] == "long"]
    assert len(long) == 1 and long[0]["seconds"] == 600 and long[0]["minimum_laps"] == 4
    assert all(not c["extra_overrides"] for c in [*nominal, *long])
    assert all(c["seed"] in (1901, 1902) for c in plan if c["extra_overrides"])


def test_command_does_not_train_or_enable_diagnostic_recording(tmp_path):
    before = deepcopy(OVERRIDES)
    for case in cases():
        cmd = command(case, tmp_path / (case["name"] + ".json"), "python")
        assert cmd[:4] == ["python", "-u", "-m", "tools.evaluate_policy"]
        assert "--observation-noise" in cmd and "--camera-trace-dir" not in cmd
        assert cmd[cmd.index("--checkpoint") + 1] == CHECKPOINT
        assert cmd.count("--override") == len(OVERRIDES) + len(case["extra_overrides"])
    assert OVERRIDES == before


@pytest.mark.parametrize("case", cases(), ids=lambda c: c["name"])
def test_pass_requires_every_start(case):
    result = assess(case, report_for(case))
    assert result["all_pass"] and result["passed"] == case["num_envs"]


def test_long_run_needs_four_continuous_laps_not_just_the_old_one_lap_gate():
    case = next(c for c in cases() if c["group"] == "long")
    report = report_for(case)
    report["full_laps"][3] = 1
    result = assess(case, report)
    assert not result["all_pass"] and result["passed"] == 7
    assert "insufficient_continuous_laps" in result["failures"][0]["reasons"]


def test_failure_is_not_hidden_by_survival_or_aggregate_metrics():
    case = cases()[0]
    report = report_for(case)
    report["numeric_gate_pass"] = False
    report["per_environment"][4]["line_failures"] = ["cross_track_p95_m"]
    result = assess(case, report)
    assert not result["all_pass"] and result["passed"] == 7
    assert result["failures"][0]["env"] == 4


def test_first_episode_termination_cannot_be_replaced_by_later_laps():
    case = cases()[0]
    report = report_for(case)
    report["first_episode_seconds"][4] = 34.14
    report["first_episode_failures"][4] = ["off_track"]
    result = assess(case, report)
    assert not result["all_pass"] and result["passed"] == 7
    assert result["failures"][0]["termination"] == ["off_track"]


@pytest.mark.parametrize("field,value", [
    ("seed", 1702), ("checkpoint", "wrong.pt"), ("num_envs", 16),
    ("observations_corruption", False), ("overrides", []),
    ("requested_seconds", 30), ("task", "DoubleFeet-LineFollow-v0"),
])
def test_report_provenance_must_match(field, value):
    case = cases()[0]
    report = report_for(case)
    report[field] = value
    with pytest.raises(ValueError, match="provenance"):
        assess(case, report)


def test_partial_reports_are_not_passes():
    case = cases()[0]
    report = report_for(case)
    report["per_environment"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        assess(case, report)


@pytest.mark.parametrize("field", ["first_episode_seconds", "full_laps"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), None])
def test_nonfinite_or_missing_survival_and_laps_are_rejected(field, value):
    case = cases()[0]
    report = report_for(case)
    report[field][0] = value
    with pytest.raises(ValueError, match="Invalid"):
        assess(case, report)


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Isaac Lab not installed")
def test_native_stability_overrides_resolve_to_real_values_not_strings():
    audits = audit_configs(cases())
    assert audits["initial_offset"]["reset_parameters"] == {
        "lateral_range": 0.03, "yaw_range": 0.16, "randomize": True,
    }
    nominal = audits["nominal"]["policy_noise_ranges"]
    noisy = audits["observation_noise2x"]["policy_noise_ranges"]
    assert noisy == {key: [2 * x for x in value] for key, value in nominal.items()}
    assert audits["lower_robot_friction"]["robot_static_friction"] == [0.6, 0.6]


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("pxr") is None, reason="USD not installed")
def test_friction_fixture_is_separate_repeatable_and_preserves_original(tmp_path, monkeypatch):
    from pathlib import Path

    from pxr import Usd
    from tools import validate_stability as validation

    root = Path(validation.__file__).resolve().parents[1]
    target = tmp_path / "arena_mu0p6.usda"
    monkeypatch.setattr(validation, "FRICTION_ARENA", target)
    before = validation.digest(root / "src/doublefeet_rl/assets/data/track/arena.usda")
    first = validation.prepare_friction_fixture(root)
    second = validation.prepare_friction_fixture(root)
    assert first == second and first["base_arena_sha256"] == before
    assert validation.digest(root / "src/doublefeet_rl/assets/data/track/arena.usda") == before
    stage = Usd.Stage.Open(str(target))
    for name in ("physics:staticFriction", "physics:dynamicFriction"):
        actual = stage.GetPrimAtPath("/Track/Materials/Floor").GetAttribute(name).Get()
        assert actual == pytest.approx(0.6)
