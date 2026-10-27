import copy
from pathlib import PurePosixPath

import pytest
import torch
from tools.audit_loading62 import (
    POLICIES,
    PROBE_SHA,
    initial_pairing,
    loading_plan,
    validate_loading,
)
from tools.probe_physics_impacts import trace_summary
from tools.refine_payload import overrides, policy_noise_overrides


def test_fixed_loading_budget_and_no_task_reward_bridge():
    usd = PurePosixPath("/frozen/base_plus1kg.usd")
    cases = loading_plan(usd)
    assert len(cases) == 4 and list(POLICIES) == ["61", "62a", "62b"]
    assert sum(c["num_envs"] for c in cases) * 3 == 144
    assert sum(c["seconds"] * c["num_envs"] for c in cases) * 3 * 500 == 1680000
    assert [(c["seed"], c["num_envs"], c["seconds"]) for c in cases] == [
        (3347, 8, 10),
        (3347, 8, 10),
        (3349, 16, 30),
        (3350, 16, 30),
    ]
    assert all(c["startup_neutral_seconds"] == 0 for c in cases)
    for i, c in enumerate(cases):
        assert c["task"] == (
            "DoubleFeet-MemoryCommandWalk-v5" if i == 0 else "DoubleFeet-MemoryRobustWalk-v5"
        )
        assert c["overrides"] == overrides(
            usd, 2.5, yaw=(0.0, 0.0, 0.08, -0.08)[i], overflow_weight=200
        ) + policy_noise_overrides(1 if i == 0 else 2)


def test_pairing_only_recorded_fields_and_no_rng_claim():
    a = dict(
        initial_domain={"mass": [1.297]},
        initial_state={"q": [0.0]},
        initial_observation={"common_prefix220": []},
    )
    assert all(initial_pairing(a, copy.deepcopy(a)).values())
    b = copy.deepcopy(a)
    b["initial_state"]["q"][0] = 0.1
    assert initial_pairing(a, b)["initial_state_equal"] is False
    assert not any("rng" in k for k in initial_pairing(a, b))
    with pytest.raises(ValueError, match="Missing"):
        initial_pairing(a, {})


@pytest.fixture
def valid_loading():
    torch.set_num_threads(1)
    case = loading_plan(PurePosixPath("/frozen/base_plus1kg.usd"))[0]
    ticks, n = 5000, 8
    trace = dict(
        active=torch.ones(ticks, n, dtype=torch.bool),
        normal_force=torch.ones(ticks, n, 11),
        joint_velocity=torch.zeros(ticks, n, 10),
        motor_effort=torch.zeros(ticks, n, 10),
    )
    report = {
        k: case[k]
        for k in ("task", "seed", "num_envs", "seconds", "overrides", "startup_neutral_seconds")
    }
    report |= dict(
        checkpoint_sha256=POLICIES["61"][2],
        source_sha256=PROBE_SHA,
        observations_corruption=True,
        policy_deterministic=True,
        startup_neutral_policy_ticks=0,
        accepted=False,
        hardware_qualified=False,
        initial_snapshot_preserves_rng_counters_history_actions_observation=True,
        sensor_names=list(range(11)),
        initial_observation={
            "shape": [n, 270],
            "common_prefix220": [[0.0] * 220 for _ in range(n)],
        },
        sensor_history_timestamp_action_unchanged_checks=500,
        first_episode_failures=[[] for _ in range(n)],
        survivors=n,
        boundary_force_max_error_N=0.0,
        startup_commands_first10_policy_ticks=[dict(raw=[1], issued=[1]) for _ in range(10)],
        foot_sensor_indices_right_left=[0, 1],
        summary=trace_summary(trace, [0, 1], 0.002),
    )
    return case, report, trace


def test_loading_keeps_startup_and_first_episode_summary(valid_loading):
    case, report, trace = valid_loading
    windows = validate_loading(case, report, POLICIES["61"][2], trace)
    assert windows["all_first_episode_samples"] == report["summary"]
    assert windows["startup_first1s"]["physics_samples_per_environment"] == [500] * 8
    assert windows["after_first1s"]["physics_samples_per_environment"] == [4500] * 8


@pytest.mark.parametrize(
    "key,value",
    [
        ("checkpoint_sha256", "wrong"),
        ("source_sha256", "wrong"),
        ("observations_corruption", False),
        ("startup_neutral_policy_ticks", 1),
        ("accepted", True),
        ("hardware_qualified", True),
    ],
)
def test_loading_rejects_changed_provenance(valid_loading, key, value):
    case, report, trace = valid_loading
    report[key] = value
    with pytest.raises(ValueError, match="provenance"):
        validate_loading(case, report, POLICIES["61"][2], trace)


def test_loading_rejects_missing_tick_and_resurrected_episode(valid_loading):
    case, report, trace = valid_loading
    bad = {k: v[:-1] for k, v in trace.items()}
    with pytest.raises(AssertionError):
        validate_loading(case, report, POLICIES["61"][2], bad)
    trace["active"][100, 0] = False
    with pytest.raises(AssertionError):
        validate_loading(case, report, POLICIES["61"][2], trace)


def test_loading_rejects_nonfinite_force(valid_loading):
    case, report, trace = valid_loading
    trace["normal_force"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        validate_loading(case, report, POLICIES["61"][2], trace)


def test_loading_rejects_changed_startup_request(valid_loading):
    case, report, trace = valid_loading
    report["startup_commands_first10_policy_ticks"][0]["issued"] = [0]
    with pytest.raises(AssertionError):
        validate_loading(case, report, POLICIES["61"][2], trace)
