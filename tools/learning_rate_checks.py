"""Reviewed optimizer-LR-only continuation; never reset weights, moments or steps."""

import copy

import torch

OLD_LR = 3e-5
NEW_LR = 1.5e-5


def assert_exact_tree(left, right):
    if type(left) is not type(right):
        raise ValueError("Checkpoint field type changed")
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape or not torch.equal(
            left.detach().cpu(), right.detach().cpu()
        ):
            raise ValueError("Checkpoint tensor changed")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Checkpoint keys changed")
        for key in left:
            assert_exact_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError("Checkpoint sequence length changed")
        for a, b in zip(left, right, strict=True):
            assert_exact_tree(a, b)
    elif left != right:
        raise ValueError("Checkpoint scalar changed")


def compare_lr_only(original, changed):
    restored = copy.deepcopy(changed)
    old = original["optimizer_state_dict"]
    new = restored["optimizer_state_dict"]
    if (not isinstance(old.get("state"), dict) or not isinstance(new.get("state"), dict)
            or not old.get("param_groups")
            or len(old["param_groups"]) != len(new.get("param_groups", []))):
        raise ValueError("Missing optimizer state or parameter groups")
    for before, after in zip(old["param_groups"], new["param_groups"], strict=True):
        if before.get("lr") != OLD_LR or after.get("lr") != NEW_LR:
            raise ValueError("Require exactly the reviewed3e-5 to1.5e-5 change")
        after["lr"] = OLD_LR
    assert_exact_tree(original, restored)
    return {"groups": len(old["param_groups"]), "before": OLD_LR, "after": NEW_LR,
            "all_non_lr_fields_equal": True, "optimizer_moments_and_steps_preserved": True}


def retarget_checkpoint(original):
    changed = copy.deepcopy(original)
    for group in changed["optimizer_state_dict"]["param_groups"]:
        group["lr"] = NEW_LR
    compare_lr_only(original, changed)
    return changed


def validate_fixed_runner_lr(algorithm):
    groups = algorithm.optimizer.param_groups
    if (algorithm.schedule != "fixed" or algorithm.learning_rate != NEW_LR
            or not groups or any(g["lr"] != NEW_LR for g in groups)):
        raise ValueError("Native fixed-schedule optimizer did not load the reviewed learning rate")


def compare_unchanged_checkpoint(original, loaded):
    """Continue a reviewed1.5e-5 checkpoint with no derivation or optimizer reset."""
    assert_exact_tree(original, loaded)
    optimizer = original.get("optimizer_state_dict", {})
    groups = optimizer.get("param_groups")
    if (not optimizer.get("state") or not groups
            or any(g.get("lr") != NEW_LR for g in groups)):
        raise ValueError("Require preserved nonempty optimizer state and actual1.5e-5 LR")
    return {"groups": len(groups), "before": NEW_LR, "after": NEW_LR,
            "all_checkpoint_fields_equal": True, "optimizer_moments_and_steps_preserved": True}

