"""Opt-in270-input contract: old220 plus five past clipped requested actions.

This contains commands the host already issued, not simulator-only delay labels.
The old executed-filter-state history remains intact. No new physical sensor is
required, but a270-input policy must never be passed to the old220-input packer.
"""

from copy import deepcopy

import torch

from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
from doublefeet_rl.observations import ObservationHistory
from doublefeet_rl.symmetry import mirror_motors, mirror_observation

MEMORY_ACTOR_DIM = 270


def requested_action(env):
    """At observation time this is the preceding issued request, before transport/filtering."""
    return env.action_manager.action.clamp(-1.0, 1.0)


class ActionMemoryHistory(ObservationHistory):
    """Host-side packer; call once per policy tick with PREVIOUS issued request, zero at reset."""

    def __init__(self, num_envs, device="cpu"):
        super().__init__(num_envs, device)
        self.requests = torch.zeros(num_envs, 5, 10, device=device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.requests[slice(None) if env_ids is None else env_ids] = 0.0

    def append(self, frame, previous_request):
        if previous_request.shape != self.requests[:, 0].shape:
            raise ValueError("Expected ten previous requested actions per robot")
        fresh = ~self.initialized
        previous_request = previous_request.clamp(-1.0, 1.0)
        self.requests[:, :-1] = self.requests[:, 1:].clone()
        self.requests[:, -1] = previous_request
        self.requests[fresh] = previous_request[fresh, None]
        return torch.cat((super().append(frame), self.requests.flatten(1)), -1)


def mirror_memory_observation(value):
    if value.shape[-1] == 47:
        return mirror_observation(value)
    if value.shape[-1] != MEMORY_ACTOR_DIM:
        raise ValueError("Action-memory actor requires270 values; critic remains47")
    old = mirror_observation(value[..., :220])
    commands = value[..., 220:].reshape(*value.shape[:-1], 5, 10)
    return torch.cat((old, mirror_motors(commands).flatten(-2)), -1)


def augment_memory_mirror(env, obs=None, actions=None):
    del env
    augmented = None
    if obs is not None:
        if set(obs.keys()) != {"policy", "critic"}:
            raise ValueError("Unexpected observation groups")
        mirrored = obs.clone()
        for key in obs.keys():
            mirrored[key] = mirror_memory_observation(obs[key])
        augmented = torch.cat([obs, mirrored], dim=0)
    controls = torch.cat([actions, mirror_motors(actions)], dim=0) if actions is not None else None
    return augmented, controls


def expand_checkpoint(checkpoint):
    """Initialize new input columns to zero; keep all prior weights and physical outputs."""
    _validate_mlp(checkpoint["actor_state_dict"], 220, 10, True)
    _validate_mlp(checkpoint["critic_state_dict"], 47, 1, False)
    if any(
        not torch.isfinite(t).all()
        for group in ("actor_state_dict", "critic_state_dict")
        for t in checkpoint[group].values()
    ):
        raise ValueError("Nonfinite model")
    result = deepcopy(checkpoint)
    weight = result["actor_state_dict"]["mlp.0.weight"]
    result["actor_state_dict"]["mlp.0.weight"] = torch.cat((weight, weight.new_zeros(128, 50)), -1)
    result["optimizer_state_dict"]["state"] = {}  # first-layer shape and moments changed
    result["infos"] = dict(checkpoint.get("infos") or {}) | {
        "observation_contract": "v5_requested_action_memory_270",
        "actor_dimension": 270,
        "critic_dimension": 47,
        "requested_action_history": "5x10 oldest-to-newest appended after old220; clipped[-1,1]",
        "optimizer_state_reset": True,
    }
    _validate_mlp(result["actor_state_dict"], 270, 10, True)
    generator = torch.Generator().manual_seed(9482)
    x = torch.randn(256, 270, generator=generator)
    before = mlp_output(checkpoint["actor_state_dict"], x[:, :220])
    after = mlp_output(result["actor_state_dict"], x)
    # Wider GEMMs may use different float32 accumulation order despite zero new
    # columns. Check double precision separately and report the float32 error.
    parent64 = {key: tensor.double() for key, tensor in checkpoint["actor_state_dict"].items()}
    expanded64 = {key: tensor.double() for key, tensor in result["actor_state_dict"].items()}
    torch.testing.assert_close(
        mlp_output(parent64, x[:, :220].double()),
        mlp_output(expanded64, x.double()),
        atol=1e-12,
        rtol=1e-12,
    )
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
    return result, float((before - after).abs().max())
