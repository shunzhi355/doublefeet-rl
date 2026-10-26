from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tools.audit_startup_transients import (
    compare_initial,
    startup_plan,
    validate_startup_report,
)
from tools.probe_physics_impacts import startup_neutral_steps, startup_request


def test_startup_prefix_is_bounded_and_leaves_original_requests_unmodified():
    raw = torch.tensor([[.2, -.3]])
    original = raw.clone()
    rng = torch.get_rng_state()
    assert startup_neutral_steps(0., .02) == 0
    assert startup_neutral_steps(.1, .02) == 5
    assert startup_neutral_steps(.2, .02) == 10
    assert startup_request(raw, 0, 0) is raw
    for step in range(10):
        issued = startup_request(raw, step, 5)
        assert torch.equal(issued, torch.zeros_like(raw) if step < 5 else raw)
        assert torch.equal(raw, original)
    assert torch.equal(rng, torch.get_rng_state())
    for value in (-.02, .22, .015, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            startup_neutral_steps(value, .02)
    for dt in (0., -.02, True, None, float("nan")):
        with pytest.raises(ValueError):
            startup_neutral_steps(.1, dt)


def test_startup_plan_changes_only_request_prefix_within_four_fixed_pairs():
    plan = startup_plan(Path("payload.usd"), Path("baseline.pt"), Path("current.pt"))
    assert len(plan) == 8 and sum(x["num_envs"] for x in plan) == 64
    for i in range(0, 8, 2):
        a, b = plan[i:i + 2]
        assert a["seconds"] == b["seconds"] == 2
        assert a["seed"] == b["seed"] == 3347
        assert {k for k in a if a[k] != b[k]} == {"name", "startup_neutral_seconds"}
        assert a["startup_neutral_seconds"] == 0 and b["startup_neutral_seconds"] == .1
        assert not any("init_state" in s or "max_target_rate" in s for s in a["overrides"])


def test_startup_pairing_rejects_missing_evidence_and_separates_noise_from_physics():
    a = {"initial_domain": {"mu": [1.]}, "initial_state": {"q": [0.]},
         "initial_observation": {"common_prefix220": [0.], "shape": [1, 220]}}
    b = deepcopy(a)
    b["initial_observation"]["shape"] = [1, 270]
    assert all(compare_initial(a, b).values())
    b["initial_domain"]["mu"][0] = .65
    b["initial_observation"]["common_prefix220"][0] = .01
    assert compare_initial(a, b) == {"domain_equal": False, "state_equal": True,
                                     "common_observation_prefix_equal": False}
    with pytest.raises(ValueError, match="missing"):
        compare_initial({}, {})


def test_startup_validation_checks_actual_intervention_and_postprefix_identity():
    case = startup_plan(Path("p"), Path("b"), Path("c"))[1]
    report = {k: v for k, v in case.items() if k not in ("name", "pair", "checkpoint")}
    report.update(checkpoint_sha256="checked", observations_corruption=True,
                  policy_deterministic=True, startup_neutral_policy_ticks=5,
                  initial_snapshot_preserves_rng_counters_history_actions_observation=True,
                  initial_domain={"mu": [1.]}, initial_state={"q": [0.]},
                  initial_observation={"shape": [8, 220]},
                  startup_commands_first10_policy_ticks=[
                      {"step": i, "time_s": .02 * i, "raw": [[.2] * 10 for _ in range(8)],
                       "issued": [[0. if i < 5 else .2] * 10 for _ in range(8)]}
                      for i in range(10)])
    validate_startup_report(case, report, "checked")
    report["startup_commands_first10_policy_ticks"][5]["issued"] = [[0.] * 10 for _ in range(8)]
    with pytest.raises(ValueError, match="after"):
        validate_startup_report(case, report, "checked")
