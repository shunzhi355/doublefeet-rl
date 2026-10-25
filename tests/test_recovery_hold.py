import importlib.util

import pytest
import torch

from doublefeet_rl.recovery_math import hold_score


def test_dense_hold_guides_standing_without_relaxing_gate():
    zero = torch.zeros(3)
    linear = torch.zeros(3, 3)
    score = hold_score(
        torch.tensor([1.0, 1.0, 0.0]),
        torch.tensor([0.18127281022505706, 0.13, 0.05]),
        linear,
        linear,
        torch.zeros(3, 10),
        torch.ones(3, 2) * 9,
        zero[:, None].repeat(1, 9),
    )
    assert score[0] == 1 and 0 < score[2] < score[1] < score[0]
    missing_foot = hold_score(
        torch.ones(3),
        torch.ones(3) * 0.18127281022505706,
        linear,
        linear,
        torch.zeros(3, 10),
        torch.zeros(3, 2),
        torch.zeros(3, 9),
    )
    assert not missing_foot.any()


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_holding_task_is_distinct_with_same_acceptance_and_stricter_target_slew():
    from doublefeet_rl.tasks.recovery_env_cfg import (
        DoubleFeetHoldingRecoveryEnvCfg,
        DoubleFeetSettledRecoveryEnvCfg,
    )

    old, new = DoubleFeetSettledRecoveryEnvCfg(), DoubleFeetHoldingRecoveryEnvCfg()
    new.validate()
    assert new.rewards.stable.func is old.rewards.stable.func
    assert new.actions.joint_pos.scale == old.actions.joint_pos.scale
    assert new.actions.joint_pos.max_target_rate == 1.0
    assert old.actions.joint_pos.max_target_rate == 2.0
    new.events.reset_base.params["standing_probability"] = 0.3
    assert new.copy().events.reset_base.params["standing_probability"] == 0.3
