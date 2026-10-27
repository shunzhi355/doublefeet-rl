from copy import deepcopy
from pathlib import Path

import pytest
from tools.compare_auxiliary58 import SCOPES, control_case
from tools.refine_payload import policy_noise_overrides
from tools.train_robustness import training_setup


def original_case(profile, seed):
    _, settings = training_setup(profile, Path("old.usd"))
    task = ("DoubleFeet-SupportYaw15MemoryWalk-v8" if seed == 217
            else "DoubleFeet-SupportYawMemoryWalk-v7")
    return dict(name="auxiliary_training_domain", task=task,
                num_envs=512, seconds=30, seed=seed,
                overrides=[s for s in [*settings, *policy_noise_overrides(2)]
                           if s.startswith("env.")])


@pytest.mark.parametrize("profile,seed", SCOPES)
def test_preserve_all512_original_settings_only_relocate_payload(profile, seed):
    original = original_case(profile, seed)
    before = deepcopy(original)
    result = control_case(original, Path("new.usd"), profile, seed)
    assert original == before
    assert result == original | {"overrides": [
        s.replace("env.scene.robot.spawn.usd_path=old.usd",
                  "env.scene.robot.spawn.usd_path=new.usd") for s in original["overrides"]]}


@pytest.mark.parametrize("profile,seed", SCOPES)
@pytest.mark.parametrize("key,value", [
    ("num_envs", 8), ("seconds", 29), ("seed", 218), ("task", "DoubleFeet-MemoryRobustWalk-v5"),
])
def test_reject_subsets_different_duration_seed_or_task(profile, seed, key, value):
    with pytest.raises(ValueError):
        control_case(original_case(profile, seed) | {key: value}, Path("new.usd"), profile, seed)


@pytest.mark.parametrize("profile,seed", SCOPES)
def test_reject_profile_seed_and_clearance_scope_mismatch(profile, seed):
    other_profile, other_seed = next(s for s in SCOPES if s != (profile, seed))
    with pytest.raises(ValueError):
        control_case(original_case(profile, seed), Path("new.usd"), profile, other_seed)
    case = original_case(other_profile, other_seed) | {"seed": seed}
    with pytest.raises(ValueError):
        control_case(case, Path("new.usd"), profile, seed)


@pytest.mark.parametrize("profile,seed", SCOPES)
@pytest.mark.parametrize("change", [
    "missing_asset", "duplicate_asset", "missing_focus", "half", "reward",
    "mass", "noise", "delay", "missing_other", "duplicate_other",
])
def test_reject_any_environment_change(profile, seed, change):
    case = original_case(profile, seed)
    settings = case["overrides"]
    if change == "missing_asset":
        settings[:] = [s for s in settings if not s.startswith("env.scene.robot.spawn.usd_path=")]
    elif change == "duplicate_asset":
        settings.append("env.scene.robot.spawn.usd_path=other.usd")
    elif change == "missing_focus":
        settings.remove("env.upper_gyro_lag_focus=True")
    elif change == "missing_other":
        settings.pop()
    elif change == "duplicate_other":
        settings.append(settings[-1])
    else:
        settings.append({
            "half": "env.upper_gyro_lag_half_focus=True",
            "reward": "env.rewards.core_clearance.weight=-8.0",
            "mass": "env.events.base_mass.params.mass_distribution_params=[0,0]",
            "noise": "env.observations.policy.enable_corruption=True",
            "delay": "env.observations.policy.base_ang_vel.params.delay_steps=[0,0]",
        }[change])
    with pytest.raises(ValueError):
        control_case(case, Path("new.usd"), profile, seed)


@pytest.mark.parametrize("profile,seed", SCOPES)
def test_reject_all_other_seed_profile_pairs(profile, seed):
    for _, other_seed in SCOPES:
        if other_seed != seed:
            with pytest.raises(ValueError):
                control_case(original_case(profile, seed), Path("new.usd"), profile, other_seed)


def test_same_clearance_weight_does_not_allow_relabelling_215_as216():
    original = original_case("support_clearance_small_step", 215)
    with pytest.raises(ValueError):
        control_case(original, Path("new.usd"), "support_clearance_continue", 216)



@pytest.mark.parametrize("profile,seed", SCOPES)
def test_task_v8_only_for217_no_silent_old_task_upgrade(profile, seed):
    original = original_case(profile, seed)
    original["task"] = ("DoubleFeet-SupportYawMemoryWalk-v7" if seed == 217
                        else "DoubleFeet-SupportYaw15MemoryWalk-v8")
    with pytest.raises(ValueError):
        control_case(original, Path("new.usd"), profile, seed)
