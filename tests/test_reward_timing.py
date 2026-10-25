import importlib.util

import pytest
import torch

from doublefeet_rl.gait_math import foot_phase, stance_probability
from doublefeet_rl.reward_timing import forecast_gait


def test_reward_forecast_matches_native_post_step_clock_without_mutation():
    phase = torch.tensor([0.99, 0.69, 0.24, 0.49])
    before = phase.clone()
    command = torch.tensor([[1.0, 0.7, 0.006]] * 4)
    moving = torch.tensor([True, True, True, False])
    future, contact = forecast_gait(phase, command, moving, 0.02)
    expected = foot_phase((phase + 0.02 * command[:, 0] * moving) % 1, command[:, 1])
    assert torch.equal(phase, before) and torch.equal(future, expected)
    torch.testing.assert_close(contact[:3], stance_probability(expected[:3]))
    assert (contact[-1] == 1).all()
    old, _ = forecast_gait(phase, command, moving, 0.02, 0)
    torch.testing.assert_close(old, foot_phase(phase, command[:, 1]))
    with pytest.raises(ValueError):
        forecast_gait(phase, command, moving, 0.02, 2)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native config needed")
def test_alignment_changes_only_four_reward_functions_not_physics_inputs_or_weights():
    from dataclasses import fields

    from doublefeet_rl.tasks.action_memory_env_cfg import MemoryBarrierWalkEnvCfg
    from doublefeet_rl.tasks.aligned_env_cfg import AlignedMemoryWalkEnvCfg

    old, new = MemoryBarrierWalkEnvCfg(), AlignedMemoryWalkEnvCfg()
    new.validate()
    assert old.actions == new.actions and old.events == new.events and old.scene == new.scene
    assert old.observations == new.observations and old.commands == new.commands
    for field in fields(old.rewards):
        a, b = getattr(old.rewards, field.name), getattr(new.rewards, field.name)
        if field.name in ("support", "clearance", "placement", "core_clearance"):
            assert a.func != b.func and a.weight == b.weight and a.params == b.params
        else:
            assert a == b
