import copy
from pathlib import Path

import pytest
from tools.compare_auxiliary61 import (
    COUNTS60,
    SEEDS,
    compare_five,
    historical_reports,
    verify_217_same_domain,
)
from tools.refine_payload import policy_noise_overrides
from tools.train_robustness import training_setup


def case(profile, task):
    _, setup = training_setup(profile, Path("somewhere/payload.usd"))
    return dict(
        name="auxiliary_training_domain",
        task=task,
        seed=217,
        num_envs=512,
        seconds=30,
        overrides=[x for x in [*setup, *policy_noise_overrides(2)] if x.startswith("env.")],
    )


def cases():
    return (
        case("exploration03_small_step", "DoubleFeet-SupportYawMemoryWalk-v7"),
        case("support_yaw10_matched_control", "DoubleFeet-SupportYawMemoryWalk-v7"),
    )


def test_reward_only_bridge_preserves_inputs():
    a, b = cases()
    old = copy.deepcopy((a, b))
    verify_217_same_domain(a, b)
    assert (a, b) == old


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_envs", 16),
        ("seed", 216),
        ("seconds", 20),
        ("task", "DoubleFeet-YawChangeMemoryWalk-v9"),
    ],
)
def test_reject_subset_seed_duration_or_wrong_task(key, value):
    a, b = cases()
    a[key] = value
    with pytest.raises(ValueError):
        verify_217_same_domain(a, b)


@pytest.mark.parametrize(
    "field",
    [
        "env.rewards.core_clearance.weight",
        "env.events.physics_material.params.static_friction_range",
        "env.observations.policy.base_ang_vel.noise.n_min",
    ],
)
def test_reject_any_other_setting_change(field):
    a, b = cases()
    a["overrides"] = [field + "=999" if x.startswith(field + "=") else x for x in a["overrides"]]
    with pytest.raises(ValueError):
        verify_217_same_domain(a, b)


@pytest.mark.parametrize("mode", ["duplicate_asset", "missing_asset", "reordered", "extra_field"])
def test_bridge_refuses_unreviewed_case_changes(mode):
    a, b = cases()
    key = "env.scene.robot.spawn.usd_path="
    if mode == "duplicate_asset":
        a["overrides"].append(key + "new")
    elif mode == "missing_asset":
        a["overrides"] = [x for x in a["overrides"] if not x.startswith(key)]
    elif mode == "reordered":
        a["overrides"].reverse()
    else:
        a["extra"] = True
    with pytest.raises(ValueError):
        verify_217_same_domain(a, b)


def reports():
    return {
        k: dict(
            per_environment=[dict(index=i, stage_failures=[]) for i in range(512)],
            initial_domain={"contact_mu": [0.8] * 512},
            survivors=512,
        )
        for k in (57, 58, 59, 60, 61)
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_all512_old_and_new_failures_retained(seed):
    r = reports()
    r[57]["per_environment"][2]["stage_failures"] = ["yaw_rate_rmse_rad_s"]
    r[59]["per_environment"][3]["stage_failures"] = ["swing_clear_fraction"]
    r[60]["per_environment"][511]["stage_failures"] = ["mean_yaw_tracking"]
    r[61]["per_environment"][10]["stage_failures"] = ["swing_clear_fraction"]
    old = copy.deepcopy(r)
    result = compare_five(seed, r)
    assert result["passed"] == {"57": 511, "58": 512, "59": 511, "60": 511, "61": 511}
    assert len(result["pairs"]) == result["attempts"] == 512
    assert result["pairs"][511]["policy60"]["stage_failures"] == ["mean_yaw_tracking"]
    assert result["pairs"][3]["policy59"]["stage_failures"] == ["swing_clear_fraction"]
    assert result["recorded_domain_identical"]
    assert not result["exact_full_state_rng_pairing_claimed"]
    assert not result["accepted"] and result["task_reward_bridge"] == (seed == 217)
    assert r == old


@pytest.mark.parametrize(
    "mode",
    [
        "missing_policy",
        "extra_policy",
        "wrong_seed",
        "domain",
        "subset",
        "reverse",
        "duplicate_index",
    ],
)
def test_five_way_comparison_refuses_missing_or_changed_inputs(mode):
    r, seed = reports(), 217
    if mode == "missing_policy":
        del r[57]
    elif mode == "extra_policy":
        r[62] = copy.deepcopy(r[61])
    elif mode == "wrong_seed":
        seed = 3600
    elif mode == "domain":
        r[60]["initial_domain"]["contact_mu"][0] = 0.9
    elif mode == "subset":
        r[60]["per_environment"].pop()
    elif mode == "reverse":
        r[60]["per_environment"].reverse()
    else:
        r[60]["per_environment"][3]["index"] = 2
    with pytest.raises(ValueError):
        compare_five(seed, r)


@pytest.mark.skipif(
    not Path("outputs/aux60_three_seed_controls_20261027/manifest.json").exists(),
    reason="Original immutable workstation evidence required",
)
def test_all_original60_reports_and_2048_quadruples_revalidated():
    r, original, paths = historical_reports(Path("outputs/aux60_three_seed_controls_20261027"))
    assert set(r) == set(SEEDS) and set(original) == set(SEEDS)
    assert len(paths) == 26
    for seed in SEEDS:
        assert set(r[seed]) == {57, 58, 59, 60}
        count = sum(not e["stage_failures"] for e in r[seed][60]["per_environment"])
        assert count == COUNTS60[seed]
