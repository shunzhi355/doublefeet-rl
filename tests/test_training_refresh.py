import importlib.util
from pathlib import Path

import pytest
import torch
from test_command_scaling import checkpoint_fixture
from tools.refresh_training_state import refresh


def test_refresh_preserves_mean_networks_and_original_and_restarts_only_training_state():
    source = checkpoint_fixture()
    source["actor_state_dict"]["distribution.std_param"] = torch.tensor([0.01] * 8 + [0.36] * 2)
    result = refresh(source)
    assert result["iter"] == source["iter"]
    assert result["optimizer_state_dict"]["state"] == {}
    assert result["optimizer_state_dict"]["param_groups"][0]["lr"] == 0.00003
    assert source["optimizer_state_dict"]["state"]
    assert source["optimizer_state_dict"]["param_groups"][0]["lr"] == 0.0003
    assert (
        result["actor_state_dict"]["distribution.std_param"].tolist()
        == [torch.tensor(0.04).item()] * 10
    )
    for key in ("actor_state_dict", "critic_state_dict"):
        for name, value in source[key].items():
            if name != "distribution.std_param":
                assert torch.equal(value, result[key][name])


def test_clamped_exploration_parameters_outside_interval_have_zero_gradient():
    std = torch.tensor([0.01, 0.36], requires_grad=True)
    std.clamp(0.015, 0.08).log().sum().backward()
    assert not std.grad.any()


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_fixed_refresh_profile_resolves_native_sampler_and_optimizer():
    from isaaclab_tasks.utils import resolve_task_config
    from tools.train_robustness import training_setup

    import doublefeet_rl.tasks  # noqa: F401

    _, settings = training_setup("refresh", Path("outputs/robust_inputs/base_plus1kg.usd"))
    _, agent = resolve_task_config(
        "DoubleFeet-BarrierWalk-v4",
        "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *settings],
    )
    assert agent.actor.distribution_cfg.learn_std is False
    assert list(agent.actor.distribution_cfg.std_range) == [0.04, 0.04]
    assert agent.algorithm.schedule == "fixed"
    assert agent.algorithm.learning_rate == 3e-5
