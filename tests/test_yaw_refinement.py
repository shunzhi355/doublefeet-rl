from pathlib import Path

from tools.train_robustness import training_setup


def test_yaw_refine_changes_only_training_yaw_weight_and_seed():
    _, before = training_setup("phase_support", Path("payload.usd"))
    seed, after = training_setup("yaw_refine", Path("payload.usd"))
    assert seed == 100
    old = dict(item.split("=", 1) for item in before)
    new = dict(item.split("=", 1) for item in after)
    assert old.keys() == new.keys()
    assert {k for k in old if old[k] != new[k]} == {"env.rewards.yaw_error.weight"}
    assert old["env.rewards.yaw_error.weight"] == "-4.0"
    assert new["env.rewards.yaw_error.weight"] == "-6.0"
    assert new["env.rewards.support.weight"] == "-12.0"


def test_margin_yaw_preserves41_barriers_and_changes_only_yaw_weight():
    _, before = training_setup("margin_refine", Path("payload.usd"))
    seed, after = training_setup("margin_yaw", Path("payload.usd"))
    assert seed == 102
    old = dict(item.split("=", 1) for item in before)
    new = dict(item.split("=", 1) for item in after)
    assert old.keys() == new.keys()
    assert {k: new[k] for k in old if old[k] != new[k]} == {
        "env.rewards.yaw_error.weight": "-6.0",
    }
    assert new["env.rewards.raw_excess.weight"] == "-1500.0"
    assert new["env.rewards.core_clearance.weight"] == "-6.0"
    assert new["env.rewards.support.weight"] == "-12.0"


def test_margin_refine_is_explicit_three_cost_change_from39_not40():
    _, before = training_setup("phase_support", Path("payload.usd"))
    seed, after = training_setup("margin_refine", Path("payload.usd"))
    assert seed == 101
    old = dict(item.split("=", 1) for item in before)
    new = dict(item.split("=", 1) for item in after)
    changed = {k: new[k] for k in old if old[k] != new[k]}
    assert old.keys() == new.keys()
    assert changed == {
        "env.rewards.yaw_error.weight": "-5.0",
        "env.rewards.raw_excess.weight": "-1500.0",
        "env.rewards.core_clearance.weight": "-6.0",
    }
    assert new["env.rewards.support.weight"] == "-12.0"
