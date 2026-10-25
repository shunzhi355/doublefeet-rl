from pathlib import Path

import pytest
from tools.train_robustness import training_setup


def test_reviewed_profiles_preserve_seed_and_unique_settings():
    for profile, expected in (("stage1", 91), ("anchored", 92), ("precision", 93), ("barrier", 94)):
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
