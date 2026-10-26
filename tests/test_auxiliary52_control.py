from copy import deepcopy
from pathlib import Path

import pytest
from tools.compare_auxiliary52 import control_case, validate_auxiliary


def original_case():
    return dict(name="auxiliary_training_domain_smoke", task="fixed-task", num_envs=512,
                seconds=30, seed=212, overrides=["env.scene.robot.spawn.usd_path=old.usd",
                                               "env.upper_gyro_lag_half_focus=True",
                                               "env.unrelated=unchanged"])


def test_control_changes_only_asset_location_and_keeps_source_case_immutable():
    original = original_case()
    before = deepcopy(original)
    result = control_case(original, Path("new.usd"))
    assert original == before
    assert result == original | {"overrides": ["env.scene.robot.spawn.usd_path=new.usd",
                                               *original["overrides"][1:]]}


@pytest.mark.parametrize("key,value", [("num_envs", 16), ("seconds", 29), ("seed", 213),
                                      ("overrides", ["env.upper_gyro_lag_half_focus=True"]),
                                      ("overrides", ["env.scene.robot.spawn.usd_path=a"]),
                                      ("overrides", ["env.upper_gyro_lag_half_focus=True",
                                                     "env.scene.robot.spawn.usd_path=a",
                                                     "env.scene.robot.spawn.usd_path=b"])])
def test_control_rejects_silent_case_changes(key, value):
    with pytest.raises(ValueError):
        control_case(original_case() | {key: value}, Path("new.usd"))


def test_control_report_rejects_unrelated_or_noisy_reports_before_counting():
    case = original_case()
    with pytest.raises(ValueError, match="provenance"):
        validate_auxiliary(case, {}, Path("candidate.pt"))
    report = dict(task=case["task"], seed=212, requested_seconds=30, num_envs=512,
                  overrides=case["overrides"], checkpoint="candidate.pt",
                  observations_corruption=True, policy_deterministic=True)
    with pytest.raises(ValueError, match="provenance"):
        validate_auxiliary(case, report, Path("candidate.pt"))
