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
