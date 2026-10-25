"""Explicit v1 -> v2 input reparameterisation; not a hardware-export converter."""

from copy import deepcopy

import torch
import torch.nn.functional as functional

from doublefeet_rl.observations import TERM_DIMS
from doublefeet_rl.parameters import ACTOR_DIM, COMMAND_SCALE_V2, CRITIC_DIM, HISTORY_LENGTH


def observation_gain(dimension, *, device=None, dtype=torch.float32):
    if dimension not in (ACTOR_DIM, CRITIC_DIM):
        raise ValueError("Only the verified 220/47 term-major contracts are supported")
    history = HISTORY_LENGTH if dimension == ACTOR_DIM else 1
    gain = torch.ones(dimension, device=device, dtype=dtype)
    start = sum(TERM_DIMS[:2]) * history
    gain[start : start + 3 * history] = gain.new_tensor(COMMAND_SCALE_V2).repeat(history)
    return gain


def _validate_mlp(state, input_dim, output_dim, actor):
    expected = {f"mlp.{index}.{kind}" for index in (0, 2, 4, 6) for kind in ("weight", "bias")}
    if actor:
        expected.add("distribution.std_param")
    if set(state) != expected:
        raise ValueError("Expected the verified unnormalised three-layer ELU MLP")
    dimensions = (input_dim, 128, 128, 128, output_dim)
    for layer, index in enumerate((0, 2, 4, 6)):
        if state[f"mlp.{index}.weight"].shape != (dimensions[layer + 1], dimensions[layer]):
            raise ValueError("Unexpected MLP weight shape")
        if state[f"mlp.{index}.bias"].shape != (dimensions[layer + 1],):
            raise ValueError("Unexpected MLP bias shape")
    if actor and state["distribution.std_param"].shape != (10,):
        raise ValueError("Unexpected actor distribution")


def convert_v1_checkpoint(checkpoint, *, source_task):
    if not source_task.startswith("DoubleFeet-") or not source_task.endswith("-v1"):
        raise ValueError("A verified v1 filtered-action source task must be explicit")
    infos = checkpoint.get("infos")
    if infos is not None and not isinstance(infos, dict):
        raise ValueError("Unexpected checkpoint metadata")
    if infos and infos.get("observation_contract") not in (None, "v1_filtered_actions"):
        raise ValueError("Refusing an incompatible or already-converted checkpoint")
    _validate_mlp(checkpoint["actor_state_dict"], ACTOR_DIM, 10, True)
    _validate_mlp(checkpoint["critic_state_dict"], CRITIC_DIM, 1, False)
    converted = deepcopy(checkpoint)
    for key, dimension in (("actor_state_dict", ACTOR_DIM), ("critic_state_dict", CRITIC_DIM)):
        weight = converted[key]["mlp.0.weight"]
        weight.div_(observation_gain(dimension, device=weight.device, dtype=weight.dtype))
    # Adam moments are coordinate-dependent. Restart them, preserving parameter
    # groups and iteration history; do not pretend the training trajectory is identical.
    optimizer = converted["optimizer_state_dict"]
    if not isinstance(optimizer.get("state"), dict) or not optimizer.get("param_groups"):
        raise ValueError("Unexpected optimizer state")
    optimizer["state"] = {}
    converted["infos"] = dict(infos or {}) | {
        "observation_contract": "v2_scaled_commands_filtered_actions",
        "command_scale": list(COMMAND_SCALE_V2),
        "source_task": source_task,
        "optimizer_state_reset": True,
    }
    return converted


def mlp_output(state, observation):
    for index in (0, 2, 4, 6):
        observation = functional.linear(
            observation, state[f"mlp.{index}.weight"], state[f"mlp.{index}.bias"]
        )
        if index != 6:
            observation = functional.elu(observation)
    return observation


def verify_equivalence(original, converted, *, samples=256):
    generator = torch.Generator().manual_seed(912)
    errors = {}
    for key, dimension in (("actor_state_dict", ACTOR_DIM), ("critic_state_dict", CRITIC_DIM)):
        original_state = {k: v.cpu() for k, v in original[key].items()}
        converted_state = {k: v.cpu() for k, v in converted[key].items()}
        observation = torch.randn(samples, dimension, generator=generator) * 0.2
        before = mlp_output(original_state, observation)
        after = mlp_output(converted_state, observation * observation_gain(dimension))
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
        errors[key] = float((before - after).abs().max())
    torch.testing.assert_close(
        original["actor_state_dict"]["distribution.std_param"],
        converted["actor_state_dict"]["distribution.std_param"],
        rtol=0,
        atol=0,
    )
    return errors
