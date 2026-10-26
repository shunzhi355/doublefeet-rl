from pathlib import Path

import pytest
from tools.train_robustness import training_setup


def test_reviewed_profiles_preserve_seed_and_unique_settings():
    for profile, expected in (
        ("stage1", 91),
        ("anchored", 92),
        ("precision", 93),
        ("barrier", 94),
        ("refresh", 95),
        ("memory", 96),
        ("memory_continue", 97),
        ("aligned", 98),
        ("phase_support", 99),
        ("yaw_refine", 100),
        ("margin_refine", 101),
        ("margin_yaw", 102),
        ("low_mu_focus", 103),
        ("full_mu_rehearsal", 104),
        ("balanced_mu", 105),
        ("imu_action_lag_focus", 106),
        ("mu_endpoint", 107),
        ("upper_mu_lag_focus", 108),
        ("endpoint_lag_rehearsal", 109),
        ("endpoint_lag_small_step", 110),
        ("upper_gyro_small_step", 111),
        ("half_gyro_small_step", 112),
    ):
        seed, settings = training_setup(profile, Path("/checked/base_plus1kg.usd"))
        assert seed == expected
        keys = [v.split("=", 1)[0] for v in settings]
        assert len(set(keys)) == len(keys)
        assert not any("max_target_rate" in k or "motor_effort" in k for k in keys)
    with pytest.raises(ValueError):
        training_setup("unknown", Path("/missing"))
    _, settings = training_setup("precision", Path("/checked/base_plus1kg.usd"))
    values = dict(s.split("=", 1) for s in settings)
    assert values["env.rewards.forward_error.weight"] == "-1.0"
    assert values["env.nominal_fraction"] == "0.25"
    assert values["env.rewards.yaw_error.weight"] == "-4.0"
    assert values["env.rewards.action_overflow.weight"] == "-500"


def test_refresh_changes_optimizer_exploration_only_not_rewards_physics():
    _, before = training_setup("barrier", Path("payload.usd"))
    _, after = training_setup("refresh", Path("payload.usd"))
    assert [s for s in before if s.startswith("env.")] == [s for s in after if s.startswith("env.")]
    values = dict(s.split("=", 1) for s in after)
    assert values["agent.algorithm.schedule"] == "fixed"
    assert values["agent.algorithm.learning_rate"] == "0.00003"
    assert values["agent.actor.distribution_cfg.learn_std"] == "False"


def test_memory_profile_and_holdout_change_only_observation_task_family():
    from tools.qualify_robustness import holdout_plan
    from tools.train_robustness import observation_task

    usd = Path("payload.usd")
    assert training_setup("memory", usd)[1] == training_setup("refresh", usd)[1]
    assert training_setup("memory_continue", usd)[1] == training_setup("memory", usd)[1]
    assert training_setup("aligned", usd)[1] == training_setup("memory", usd)[1]
    old, new = holdout_plan(usd), holdout_plan(usd, memory=True)
    assert sum(c["num_envs"] for c in new) == 416
    for a, b in zip(old, new, strict=True):
        assert b == a | {"task": observation_task(a["task"], memory=True)}
    with pytest.raises(ValueError):
        observation_task("DoubleFeet-SettledRecovery-v1", memory=True)


def test_phase_support_changes_one_training_weight_not_clock_physics_or_gates():
    _, old = training_setup("aligned", Path("payload.usd"))
    _, new = training_setup("phase_support", Path("payload.usd"))
    a, b = (dict(s.split("=", 1) for s in values) for values in (old, new))
    assert a.keys() == b.keys()
    assert {key for key in a if a[key] != b[key]} == {"env.rewards.support.weight"}
    assert a["env.rewards.support.weight"] == "-4.0"
    assert b["env.rewards.support.weight"] == "-12.0"


def test_low_mu_curriculum_changes_only_training_material_range_not41_rewards_or_gates():
    _, before = training_setup("margin_refine", Path("payload.usd"))
    seed, after = training_setup("low_mu_focus", Path("payload.usd"))
    assert seed == 103
    old = dict(item.split("=", 1) for item in before)
    new = dict(item.split("=", 1) for item in after)
    assert all(new[key] == value for key, value in old.items())
    assert {key: value for key, value in new.items() if key not in old} == {
        "env.events.physics_material.params.static_friction_range": "[0.65,0.8]",
        "env.events.physics_material.params.dynamic_friction_range": "[0.65,0.8]",
    }
    assert new["env.nominal_fraction"] == "0.25"
    assert new["env.rewards.yaw_error.weight"] == "-5.0"


def test_full_mu_rehearsal_restores_only_training_range_from43():
    _, before = training_setup("low_mu_focus", Path("payload.usd"))
    seed, after = training_setup("full_mu_rehearsal", Path("payload.usd"))
    assert seed == 104
    old, new = (dict(item.split("=", 1) for item in rows) for rows in (before, after))
    changed = {key for key in old if old[key] != new[key]}
    assert old.keys() == new.keys()
    assert changed == {
        "env.events.physics_material.params.static_friction_range",
        "env.events.physics_material.params.dynamic_friction_range",
    }
    assert all(old[key] == "[0.65,0.8]" and new[key] == "[0.65,1.1]" for key in changed)
    _, original41 = training_setup("margin_refine", Path("payload.usd"))
    assert all(new[key] == value for key, value in (s.split("=", 1) for s in original41))


def test_native_material_probe_accepts_only_bounded_finite_intervals():
    from tools.probe_robustness import friction_probe_range

    assert friction_probe_range(.6) == (.6, .6)
    assert friction_probe_range(.6, [.65, .8]) == (.65, .8)
    for bad in ([], [.8], [.8, .65], [.1, .8], [.65, 2], [True, 1],
                [.65, float("nan")], [.65, float("inf")], [.65, "0.8"]):
        with pytest.raises(ValueError):
            friction_probe_range(.6, bad)


def test_balanced_mu_changes_only_training_density_not_range_rewards_or_evaluation():
    _, before = training_setup("full_mu_rehearsal", Path("payload.usd"))
    seed, after = training_setup("balanced_mu", Path("payload.usd"))
    assert seed == 105
    assert after == [*before, "env.events.physics_material.params.stratify_at=0.8"]
    values = dict(row.split("=", 1) for row in after)
    assert values["env.events.physics_material.params.static_friction_range"] == "[0.65,1.1]"
    assert values["env.nominal_fraction"] == "0.25"


def test_joint_lag_focus_changes_only_training_sampling_not_physics_or_rewards():
    _, before = training_setup("balanced_mu", Path("payload.usd"))
    seed, after = training_setup("imu_action_lag_focus", Path("payload.usd"))
    assert seed == 106
    assert after == [*before, "env.imu_action_lag_focus=True"]


def test_mu_endpoint_changes_only_training_material_density_not_lags_or_rewards():
    _, before = training_setup("balanced_mu", Path("payload.usd"))
    seed, after = training_setup("mu_endpoint", Path("payload.usd"))
    assert seed == 107
    assert after == [*before, "env.events.physics_material.params.endpoint_focus=True"]


def test_upper_lag_changes_only_training_delay_cohort_preserving47endpoint_curriculum():
    _, before = training_setup("mu_endpoint", Path("payload.usd"))
    seed, after = training_setup("upper_mu_lag_focus", Path("payload.usd"))
    assert seed == 108
    assert after == [*before, "env.imu_action_lag_focus=True", "env.imu_action_lag_upper_only=True"]


def test_endpoint_lag_rehearsal_only_adds_one_flag_to48_without_startup_changes():
    _, before = training_setup("upper_mu_lag_focus", Path("payload.usd"))
    seed, after = training_setup("endpoint_lag_rehearsal", Path("payload.usd"))
    assert seed == 109
    assert after == [*before, "env.endpoint_imu_action_lag_focus=True"]
    assert not any("init_state" in s or "neutral" in s for s in after)


def test_small_step_changes_only_learning_rate_and_seed_not_domain_or_gate():
    _, before = training_setup("endpoint_lag_rehearsal", Path("payload.usd"))
    seed, after = training_setup("endpoint_lag_small_step", Path("payload.usd"))
    assert seed == 110 and len(before) == len(after)
    assert [(a, b) for a, b in zip(before, after, strict=True) if a != b] == [
        ("agent.algorithm.learning_rate=0.00003", "agent.algorithm.learning_rate=0.000015")]
    assert "agent.algorithm.schedule=fixed" in after
    assert "env.endpoint_imu_action_lag_focus=True" in after
