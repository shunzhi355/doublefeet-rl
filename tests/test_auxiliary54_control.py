from copy import deepcopy
from pathlib import Path

import pytest
from tools.compare_auxiliary54 import control_case
from tools.refine_payload import policy_noise_overrides
from tools.train_robustness import training_setup


def original_case():
    _, settings = training_setup("upper_gyro_rehearsal_small_step", Path("old.usd"))
    return dict(name="auxiliary_training_domain", task="DoubleFeet-AlignedMemoryWalk-v6",
                num_envs=512, seconds=30, seed=213,
                overrides=[s for s in [*settings, *policy_noise_overrides(2)]
                           if s.startswith("env.")])


def test_parent_control_preserves_all_settings_except_asset_location():
    original = original_case()
    before = deepcopy(original)
    result = control_case(original, Path("new.usd"))
    assert original == before
    assert result == original | {"overrides": [
        s.replace("env.scene.robot.spawn.usd_path=old.usd",
                  "env.scene.robot.spawn.usd_path=new.usd") for s in original["overrides"]]}


@pytest.mark.parametrize("key,value", [
    ("num_envs", 16), ("seconds", 29), ("seed", 212), ("task", "DoubleFeet-MemoryRobustWalk-v5"),
])
def test_control_rejects_different_scope(key, value):
    with pytest.raises(ValueError):
        control_case(original_case() | {key: value}, Path("new.usd"))


@pytest.mark.parametrize("change", [
    "missing_asset", "duplicate_asset", "missing_focus", "half", "quarter",
    "reward", "mass", "noise", "delay", "missing_other", "duplicate_other",
])
def test_control_rejects_any_unreviewed_override_change(change):
    case = original_case()
    settings = case["overrides"]
    if change == "missing_asset":
        settings[:] = [s for s in settings if not s.startswith("env.scene.robot.spawn.usd_path=")]
    elif change == "duplicate_asset":
        settings.append("env.scene.robot.spawn.usd_path=other.usd")
    elif change == "missing_focus":
        settings.remove("env.upper_gyro_lag_focus=True")
    elif change in ("half", "quarter"):
        flag = "half" if change == "half" else "three_quarter"
        settings.append("env.upper_gyro_lag_" + flag + "_focus=True")
    elif change == "missing_other":
        settings.pop()
    elif change == "duplicate_other":
        settings.append(settings[-1])
    else:
        settings.append({
            "reward": "env.rewards.yaw_error.weight=-4.0",
            "mass": "env.events.base_mass.params.mass_distribution_params=[0,0]",
            "noise": "env.observations.policy.enable_corruption=True",
            "delay": "env.observations.policy.base_ang_vel.params.delay_steps=[0,0]",
        }[change])
    with pytest.raises(ValueError):
        control_case(case, Path("new.usd"))
