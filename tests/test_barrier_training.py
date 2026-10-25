import importlib.util

import pytest
import torch

from doublefeet_rl.gait_math import core_clearance_cost, raw_excess_cost


def test_real_excess_does_not_modify_or_penalize_valid_actions():
    raw = torch.tensor([[.95, 1., -1.], [1.03, -.99, -1.06]])
    before = raw.clone()
    cost = raw_excess_cost(raw)
    assert torch.equal(before, raw)
    assert cost[0] == 0
    assert float(cost[1]) == pytest.approx(.03, abs=1e-6)


def test_core_clearance_is_phase_and_motion_specific():
    phase = torch.tensor([[.75, .25]]*3)
    height = torch.tensor([[0., -.01], [.004, -.01], [0., 0.]])
    moving = torch.tensor([True, True, False])
    cost = core_clearance_cost(phase, height, moving)
    torch.testing.assert_close(cost, torch.tensor([1.125, 0., 0.]))


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_barrier_refinement_does_not_expand_action_or_motor_limits():
    from doublefeet_rl.tasks.barrier_env_cfg import DoubleFeetBarrierWalkEnvCfg
    from doublefeet_rl.tasks.robust_env_cfg import DoubleFeetRobustWalkEnvCfg
    old, new = DoubleFeetRobustWalkEnvCfg(), DoubleFeetBarrierWalkEnvCfg()
    new.validate()
    assert new.actions == old.actions
    assert new.observations == old.observations
    assert new.scene.robot.actuators == old.scene.robot.actuators
    assert not hasattr(old.rewards, "core_clearance")
    new.rewards.raw_excess.weight = -10
    assert new.copy().rewards.raw_excess.weight == -10
