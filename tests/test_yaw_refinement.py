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
