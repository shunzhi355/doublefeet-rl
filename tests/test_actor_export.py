import pytest
import torch
from tools.export_actor_checked import actor_module

from doublefeet_rl.command_scaling import mlp_output


@pytest.mark.parametrize(
    "dimension,contract", [(220, "v2_scaled_220"), (270, "v5_requested_action_memory_270")]
)
def test_checked_export_preserves_raw_mean_and_rejects_wrong_contract(dimension, contract):
    generator = torch.Generator().manual_seed(76)
    dims = [dimension, 128, 128, 128, 10]
    state = {}
    for i, (left, right) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        state[f"mlp.{i * 2}.weight"] = torch.randn(right, left, generator=generator) * 0.1
        state[f"mlp.{i * 2}.bias"] = torch.randn(right, generator=generator) * 0.1
    state["distribution.std_param"] = torch.ones(10) * 0.04
    model = actor_module(state, contract)
    observation = torch.randn(3, dimension, generator=generator)
    torch.testing.assert_close(model(observation), mlp_output(state, observation), rtol=0, atol=0)
    wrong = "v5_requested_action_memory_270" if dimension == 220 else "v2_scaled_220"
    with pytest.raises(ValueError, match="shape"):
        actor_module(state, wrong)
    state["mlp.0.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        actor_module(state, contract)
