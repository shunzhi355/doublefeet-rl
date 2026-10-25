import importlib.util

import pytest
import torch
from test_command_scaling import checkpoint_fixture

from doublefeet_rl.action_memory import (
    ActionMemoryHistory,
    expand_checkpoint,
    mirror_memory_observation,
    requested_action,
)
from doublefeet_rl.observations import ObservationHistory


def test_extended_history_keeps_old_layout_and_command_history_partial_resets():
    old, new = ObservationHistory(2), ActionMemoryHistory(2)
    for step in range(7):
        frame = torch.full((2, 44), float(step))
        command = torch.full((2, 10), step * 0.1)
        a, b = old.append(frame), new.append(frame, command)
        assert b.shape == (2, 270)
        torch.testing.assert_close(a, b[:, :220], rtol=0, atol=0)
        torch.testing.assert_close(b[:, -10:], command, rtol=0, atol=0)
    torch.testing.assert_close(
        b[0, 220:].reshape(5, 10)[:, 0], torch.tensor([0.2, 0.3, 0.4, 0.5, 0.6])
    )
    new.reset([1])
    b = new.append(torch.zeros(2, 44), torch.ones(2, 10) * 0.7)
    assert (b[1, 220:] == 0.7).all() and (b[0, 220:230] == 0.3).all()


def test_conversion_and_mirror_are_explicit_and_preserve_parent():
    parent = checkpoint_fixture()
    expanded, error = expand_checkpoint(parent)
    assert error < 1e-5
    assert parent["actor_state_dict"]["mlp.0.weight"].shape[1] == 220
    assert expanded["actor_state_dict"]["mlp.0.weight"].shape[1] == 270
    assert not expanded["actor_state_dict"]["mlp.0.weight"][:, 220:].any()
    x = torch.randn(4, 270)
    torch.testing.assert_close(mirror_memory_observation(mirror_memory_observation(x)), x)
    with pytest.raises(ValueError):
        mirror_memory_observation(torch.zeros(1, 220))
    with pytest.raises(ValueError):
        expand_checkpoint(expanded)


def test_observation_uses_issued_request_not_transport_queue_or_future_action():
    from types import SimpleNamespace

    raw = torch.tensor([[2.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0]])
    env = SimpleNamespace(action_manager=SimpleNamespace(action=raw))
    result = requested_action(env)
    assert result[0, 0] == 1 and result[0, -1] == -1
    assert raw[0, 0] == 2  # observation cannot change commands or clipping diagnostics


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_memory_addition_preserves_all_physics_actions_rewards_and_old_observation_terms():
    from dataclasses import fields

    from doublefeet_rl.tasks.action_memory_env_cfg import (
        MemoryBarrierWalkEnvCfg,
        MemoryNominalLineEnvCfg,
        MemoryNominalWalkEnvCfg,
        MemoryRobustLineEnvCfg,
        MemoryRobustWalkEnvCfg,
    )
    from doublefeet_rl.tasks.barrier_env_cfg import DoubleFeetBarrierWalkEnvCfg
    from doublefeet_rl.tasks.command_env_cfg import (
        DoubleFeetCommandLineEnvCfg,
        DoubleFeetCommandWalkEnvCfg,
    )
    from doublefeet_rl.tasks.robust_env_cfg import (
        DoubleFeetRobustLineEnvCfg,
        DoubleFeetRobustWalkEnvCfg,
    )

    for old_cls, new_cls in (
        (DoubleFeetBarrierWalkEnvCfg, MemoryBarrierWalkEnvCfg),
        (DoubleFeetCommandWalkEnvCfg, MemoryNominalWalkEnvCfg),
        (DoubleFeetCommandLineEnvCfg, MemoryNominalLineEnvCfg),
        (DoubleFeetRobustWalkEnvCfg, MemoryRobustWalkEnvCfg),
        (DoubleFeetRobustLineEnvCfg, MemoryRobustLineEnvCfg),
    ):
        old, new = old_cls(), new_cls()
        new.validate()
        assert old.actions == new.actions and old.events == new.events
        assert old.scene == new.scene and old.rewards == new.rewards
        assert old.observations.critic == new.observations.critic
        for field in fields(old.observations.policy):
            assert getattr(old.observations.policy, field.name) == getattr(
                new.observations.policy, field.name
            )
        new.observations.policy.requested_actions.scale = 0.5
        assert new.copy().observations.policy.requested_actions.scale == 0.5
