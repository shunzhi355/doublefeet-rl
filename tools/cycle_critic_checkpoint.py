"""Zero-embed a47-input critic and its Adam moments; preserve the actor exactly."""

from copy import deepcopy

import torch

from doublefeet_rl.command_scaling import _validate_mlp
from tools.learning_rate_checks import assert_exact_tree

KEY = "mlp.0.weight"


def moment_state(checkpoint, width):
    matches = [state for state in checkpoint["optimizer_state_dict"]["state"].values()
               if isinstance(state.get("exp_avg"), torch.Tensor)
               and state["exp_avg"].shape == (128, width)]
    if len(matches) != 1:
        raise ValueError("Need one unambiguous populated first-critic-layer Adam state")
    state = matches[0]
    if (set(state) != {"step", "exp_avg", "exp_avg_sq"}
            or state["exp_avg_sq"].shape != (128, width)):
        raise ValueError("Unexpected Adam state fields or shape")
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Nonfinite critic optimizer state")
    return state


def resize_critic(checkpoint, old, new):
    _validate_mlp(checkpoint["actor_state_dict"], 270, 10, True)
    _validate_mlp(checkpoint["critic_state_dict"], old, 1, False)
    if not all(torch.isfinite(v).all() for k in ("actor_state_dict", "critic_state_dict")
               for v in checkpoint[k].values()):
        raise ValueError("Nonfinite model")
    moment_state(checkpoint, old)
    changed = deepcopy(checkpoint)
    state = moment_state(changed, old)
    def resize(value):
        return (torch.cat((value, value.new_zeros(128, new-old)), -1)
                if new > old else value[:, :new].clone())
    changed["critic_state_dict"][KEY] = resize(changed["critic_state_dict"][KEY])
    for name in ("exp_avg", "exp_avg_sq"):
        state[name] = resize(state[name])
    _validate_mlp(changed["critic_state_dict"], new, 1, False)
    assert_exact_tree(checkpoint["actor_state_dict"], changed["actor_state_dict"])
    return changed


def expand_cycle_checkpoint(original):
    changed = resize_critic(original, 47, 98)
    changed["infos"] = dict(original.get("infos") or {}) | {
        "critic_dimension": 98, "actor_dimension": 270,
        "cycle_critic_state": "50 body-y error samples oldest-to-newest plus fill fraction",
        "critic_new_columns_zero_initialized": True,
        "optimizer_state_reset": False,
    }
    # Undo ONLY the declared embedding and metadata changes and compare the full tree.
    restored = resize_critic(changed, 98, 47)
    restored["infos"] = deepcopy(original.get("infos"))
    assert_exact_tree(original, restored)
    return changed


def expand_privileged_checkpoint(original):
    changed = resize_critic(original, 47, 208)
    changed['infos'] = dict(original.get('infos') or {}) | {
        'actor_dimension': 270, 'critic_dimension': 208,
        'critic_layout': 'v14_47+51cycle+50requests+2summary+53domain+5contact',
        'critic_new_columns_zero_initialized': True, 'optimizer_state_reset': False,
    }
    restored = resize_critic(changed, 208, 47)
    restored['infos'] = deepcopy(original.get('infos'))
    assert_exact_tree(original, restored)
    return changed


