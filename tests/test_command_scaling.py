from copy import deepcopy

import pytest
import torch

from doublefeet_rl.command_scaling import (
    convert_v1_checkpoint,
    observation_gain,
    verify_equivalence,
)
from doublefeet_rl.observations import (
    TERM_DIMS,
    ObservationHistory,
    pack_frame,
    pack_frame_v2,
)
from doublefeet_rl.parameters import COMMAND_SCALE_V2
from doublefeet_rl.symmetry import mirror_observation


def checkpoint_fixture():
    generator = torch.Generator().manual_seed(14)
    checkpoint = {"iter": 1999, "infos": None}
    for key, dims in (
        ("actor_state_dict", (220, 128, 128, 128, 10)),
        ("critic_state_dict", (47, 128, 128, 128, 1)),
    ):
        state = {}
        for index, ins, outs in zip((0, 2, 4, 6), dims[:-1], dims[1:], strict=True):
            state[f"mlp.{index}.weight"] = torch.randn(outs, ins, generator=generator) * 0.1
            state[f"mlp.{index}.bias"] = torch.randn(outs, generator=generator) * 0.1
        checkpoint[key] = state
    checkpoint["actor_state_dict"]["distribution.std_param"] = torch.ones(10) * 0.2
    checkpoint["optimizer_state_dict"] = {
        "state": {0: {"exp_avg": torch.ones(128, 220)}},
        "param_groups": [{"lr": 0.0003, "params": [0]}],
    }
    return checkpoint


def test_conversion_preserves_outputs_source_and_distribution_resets_adam():
    source = checkpoint_fixture()
    before = deepcopy(source)
    converted = convert_v1_checkpoint(source, source_task="DoubleFeet-ClearStep-v1")
    assert max(verify_equivalence(source, converted).values()) < 1e-5
    assert converted["iter"] == 1999
    assert converted["optimizer_state_dict"]["state"] == {}
    assert (
        converted["optimizer_state_dict"]["param_groups"]
        == before["optimizer_state_dict"]["param_groups"]
    )
    assert source["infos"] is None
    assert source["optimizer_state_dict"]["state"]
    for key in ("actor_state_dict", "critic_state_dict"):
        for name, value in source[key].items():
            torch.testing.assert_close(value, before[key][name], rtol=0, atol=0)
            if name != "mlp.0.weight":
                torch.testing.assert_close(value, converted[key][name], rtol=0, atol=0)


@pytest.mark.parametrize("task", ["DoubleFeet-Walk-v0", "DoubleFeet-CommandWalk-v2", "other"])
def test_conversion_rejects_wrong_contract(task):
    with pytest.raises(ValueError):
        convert_v1_checkpoint(checkpoint_fixture(), source_task=task)


def test_conversion_rejects_double_conversion_and_unverified_network():
    original = checkpoint_fixture()
    converted = convert_v1_checkpoint(original, source_task="DoubleFeet-ClearStep-v1")
    with pytest.raises(ValueError, match="already-converted"):
        convert_v1_checkpoint(converted, source_task="DoubleFeet-ClearStep-v1")
    original["actor_state_dict"]["normalizer.mean"] = torch.zeros(220)
    with pytest.raises(ValueError, match="unnormalised"):
        convert_v1_checkpoint(original, source_task="DoubleFeet-ClearStep-v1")


@pytest.mark.parametrize("dimension,start,length", [(220, 30, 15), (47, 6, 3)])
def test_gain_exact_layout_and_mirror_commutes(dimension, start, length):
    gain = observation_gain(dimension)
    torch.testing.assert_close(gain[:start], torch.ones(start))
    torch.testing.assert_close(gain[start + length :], torch.ones(dimension - start - length))
    torch.testing.assert_close(
        gain[start : start + length], torch.tensor(COMMAND_SCALE_V2).repeat(length // 3)
    )
    observations = torch.randn(4, dimension)
    torch.testing.assert_close(
        mirror_observation(observations * gain), mirror_observation(observations) * gain
    )
    with pytest.raises(ValueError):
        observation_gain(44)


def test_packer_scales_physical_commands_before_history_without_mutating_inputs():
    terms = [torch.randn(2, dim) for dim in TERM_DIMS]
    saved = [value.clone() for value in terms]
    old, new = ObservationHistory(2), ObservationHistory(2)
    for step in range(6):
        terms[2] = saved[2] + step * 0.01
        v1 = old.append(pack_frame(*terms))
        v2 = new.append(pack_frame_v2(*terms))
        torch.testing.assert_close(v2, v1 * observation_gain(220))
    for index in (0, 1, 3, 4, 5, 6, 7):
        torch.testing.assert_close(terms[index], saved[index], rtol=0, atol=0)
