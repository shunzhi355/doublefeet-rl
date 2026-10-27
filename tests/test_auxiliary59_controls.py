from copy import deepcopy
from pathlib import Path

import pytest
from tools.compare_auxiliary59 import compare_all, verify_217_task_bridge
from tools.refine_payload import policy_noise_overrides
from tools.train_robustness import training_setup


def bridge_cases():
    result = []
    for n, profile, task in (
        (59, "support_yaw10_matched_control", "DoubleFeet-SupportYawMemoryWalk-v7"),
        (58, "support_yaw15_small_step", "DoubleFeet-SupportYaw15MemoryWalk-v8"),
    ):
        _, setup = training_setup(profile, Path(f"model{n}.usd"))
        result.append(dict(name="auxiliary_training_domain", task=task,
            num_envs=512, seconds=30, seed=217,
            overrides=[s for s in [*setup, *policy_noise_overrides(2)] if s.startswith("env.")]))
    return result


def test_reward_task_and_asset_relocation_only_bridge_is_read_only():
    cases = bridge_cases()
    before = deepcopy(cases)
    verify_217_task_bridge(*cases)
    assert cases == before


@pytest.mark.parametrize("policy", [0, 1])
@pytest.mark.parametrize("key,value", [
    ("seed", 216), ("num_envs", 8), ("seconds", 29), ("task", "DoubleFeet-MemoryRobustWalk-v5"),
    ("name", "a_different_case"),
])
def test_no_seed_subset_duration_or_unreviewed_task_bridge(policy, key, value):
    cases = bridge_cases()
    cases[policy][key] = value
    with pytest.raises(ValueError):
        verify_217_task_bridge(*cases)


@pytest.mark.parametrize("policy", [0, 1])
@pytest.mark.parametrize("change", ["remove", "duplicate_asset", "reward", "noise", "lag"])
def test_every_environment_override_must_be_preserved(policy, change):
    cases = bridge_cases()
    settings = cases[policy]["overrides"]
    if change == "remove":
        settings.pop()
    else:
        settings.append({
            "duplicate_asset": "env.scene.robot.spawn.usd_path=unexpected.usd",
            "reward": "env.rewards.core_clearance.weight=-8.0",
            "noise": "env.observations.policy.enable_corruption=True",
            "lag": "env.actions.joint_pos.delay_steps=[0,0]",
        }[change])
    with pytest.raises(ValueError):
        verify_217_task_bridge(*cases)


def reports():
    return {k: dict(initial_domain={"example": [0.7]*512}, survivors=512,
        per_environment=[dict(index=i, stage_failures=[]) for i in range(512)])
        for k in (57, 58, 59)}


@pytest.mark.parametrize("seed", [214, 215, 216, 217])
def test_compare_retains_all512_triples_including_old_and_new_failures(seed):
    data = reports()
    data[57]["per_environment"][10]["stage_failures"] = ["yaw_rate_rmse_rad_s"]
    data[58]["per_environment"][11]["stage_failures"] = ["swing_clear_fraction"]
    data[59]["per_environment"][12]["stage_failures"] = ["mean_yaw_tracking"]
    before = deepcopy(data)
    result = compare_all(seed, data)
    assert data == before
    assert result["passed"] == {"57": 511, "58": 511, "59": 511}
    assert len(result["pairs"]) == 512
    assert result["pairs"][10]["policy57"]["stage_failures"] == ["yaw_rate_rmse_rad_s"]
    assert result["pairs"][11]["policy58"]["stage_failures"] == ["swing_clear_fraction"]
    assert result["pairs"][12]["policy59"]["stage_failures"] == ["mean_yaw_tracking"]
    assert result["task_reward_bridge"] == (seed == 217)
    assert not result["accepted"] and not result["exact_full_state_rng_pairing_claimed"]


@pytest.mark.parametrize("policy", [57, 58, 59])
@pytest.mark.parametrize("change", ["missing", "subset", "reorder", "duplicate", "domain"])
def test_cannot_drop_policy_or_failure_or_change_domain(policy, change):
    data = reports()
    if change == "missing":
        data.pop(policy)
    elif change == "domain":
        data[policy]["initial_domain"]["example"][5] = 0.8
    else:
        entries = data[policy]["per_environment"]
        if change == "subset":
            entries.pop()
        elif change == "reorder":
            entries.reverse()
        else:
            entries[-1] = entries[0]
    with pytest.raises(ValueError):
        compare_all(217, data)


def test_unplanned_seed_is_rejected():
    with pytest.raises(ValueError):
        compare_all(218, reports())
