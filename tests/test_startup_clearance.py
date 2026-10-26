from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tools.audit_startup_transients import (
    clearance_plan,
    compare_clearance_initial,
    startup_plan,
    validate_clearance_report,
)

from doublefeet_rl.parameters import model_metadata


def sample(clearance):
    return {
        "initial_domain": {"mu": [1.] * 8},
        "initial_state": {
            "root_xyz_relative": [[.01, -.02, model_metadata()["nominal_root_height_m"]
                                   + clearance] for _ in range(8)],
            "sole_names_right_left": ["right_foot", "left_foot"],
            "sole_minimum_height_right_left_m": [[clearance] * 2 for _ in range(8)],
            "joint_pos": [[0.] * 10 for _ in range(8)],
        },
        "initial_observation": {"common_prefix220": [[0.] * 220 for _ in range(8)]},
    }


def test_clearance_plan_keeps_neutral_plan_and_changes_only_explicit_initial_height():
    paths = [Path(x) for x in ("payload.usd", "baseline.pt", "current.pt")]
    original = startup_plan(*paths)
    rng = torch.get_rng_state()
    plan = clearance_plan(*paths)
    assert torch.equal(rng, torch.get_rng_state())
    assert startup_plan(*paths) == original
    assert len(plan) == len({c["name"] for c in plan}) == 8
    assert sum(c["num_envs"] for c in plan) == 64
    for i in range(0, 8, 2):
        high, low = plan[i:i + 2]
        assert high["seed"] == low["seed"] == 3347
        assert high["seconds"] == low["seconds"] == 2
        assert high["startup_neutral_seconds"] == low["startup_neutral_seconds"] == 0
        assert high["spawn_clearance_m"] == .002 and low["spawn_clearance_m"] == 0
        assert {k for k in high if high[k] != low[k]} == {
            "name", "spawn_clearance_m", "overrides"}
        assert high["overrides"][:-1] == low["overrides"][:-1] == original[i]["overrides"]
        assert high["overrides"][-1].startswith("env.scene.robot.init_state.pos=")
        assert low["overrides"][-1].startswith("env.scene.robot.init_state.pos=")


def test_clearance_validation_checks_actual_geometry_not_just_override_string():
    plan = clearance_plan(Path("u"), Path("b"), Path("c"))
    for case in plan:
        validate_clearance_report(case, sample(case["spawn_clearance_m"]))
    low = plan[1]
    bad = sample(0.)
    bad["initial_state"]["sole_minimum_height_right_left_m"][0][1] = -.001
    with pytest.raises(ValueError, match="clearance"):
        validate_clearance_report(low, bad)
    with pytest.raises(ValueError, match="clearance"):
        validate_clearance_report(low, sample(.002))
    bad = sample(0.)
    bad["initial_state"]["root_xyz_relative"][0][2] = float("nan")
    with pytest.raises(ValueError, match="clearance"):
        validate_clearance_report(low, bad)
    bad = sample(0.)
    bad["initial_state"]["sole_names_right_left"].reverse()
    with pytest.raises(ValueError, match="geometry"):
        validate_clearance_report(low, bad)
    with pytest.raises(ValueError, match="fixed"):
        validate_clearance_report(low | {"spawn_clearance_m": True}, sample(0.))


def test_pairing_exempts_only_expected_root_and_both_sole_height_differences():
    high, low = sample(.002), sample(0.)
    saved = deepcopy((high, low))
    assert all(compare_clearance_initial(high, low).values())
    assert (high, low) == saved
    for field in ("root_xyz_relative", "joint_pos"):
        changed = deepcopy(low)
        changed["initial_state"][field][0][0] = .1
        assert not compare_clearance_initial(high, changed)["other_actual_state_equal"]
    changed = deepcopy(low)
    changed["initial_state"]["sole_minimum_height_right_left_m"][0][1] = .001
    assert not compare_clearance_initial(high, changed)["root_and_both_soles_lowered_2mm"]
    changed = deepcopy(low)
    changed["initial_domain"]["mu"][0] = .65
    assert not compare_clearance_initial(high, changed)["domain_equal"]
    changed = deepcopy(low)
    changed["initial_observation"]["common_prefix220"][0][1] = .1
    assert not compare_clearance_initial(high, changed)["common_observation_prefix_equal"]
    with pytest.raises(ValueError, match="missing"):
        compare_clearance_initial({}, {})
