import copy
from types import SimpleNamespace

import pytest
import torch
from tools.learning_rate_checks import (
    assert_exact_tree,
    compare_lr_only,
    compare_unchanged_checkpoint,
    retarget_checkpoint,
    validate_fixed_runner_lr,
)


def fixture():
    return {
        "actor_state_dict": {"weight": torch.arange(6.).reshape(2, 3)},
        "critic_state_dict": {"weight": torch.ones(2)}, "iter": 21573, "infos": None,
        "optimizer_state_dict": {
            "state": {0: {"step": torch.tensor(600.), "exp_avg": torch.ones(2),
                          "exp_avg_sq": torch.full((2,), .2)}},
            "param_groups": [{"params": [0], "lr": 3e-5, "betas": (.9, .999), "eps": 1e-8}],
        },
    }


def test_retarget_only_lr_preserves_source_moments_steps_weights_and_rng():
    original = fixture()
    snapshot, rng = copy.deepcopy(original), torch.get_rng_state().clone()
    result = retarget_checkpoint(original)
    assert compare_lr_only(original, result)["all_non_lr_fields_equal"]
    assert_exact_tree(original, snapshot)
    assert torch.equal(rng, torch.get_rng_state())
    assert result["optimizer_state_dict"]["param_groups"][0]["lr"] == 1.5e-5
    for change in ("moment", "step", "weight", "iter", "infos", "betas", "dtype", "lr"):
        bad = copy.deepcopy(result)
        if change in ("moment", "step"):
            field = "exp_avg" if change == "moment" else "step"
            bad["optimizer_state_dict"]["state"][0][field] += 1
        elif change == "weight":
            bad["actor_state_dict"]["weight"] += 1
        elif change == "dtype":
            bad["actor_state_dict"]["weight"] = bad["actor_state_dict"]["weight"].double()
        elif change in ("lr", "betas"):
            bad["optimizer_state_dict"]["param_groups"][0][change] = 3e-5
        else:
            bad[change] = 1
        with pytest.raises(ValueError):
            compare_lr_only(original, bad)
    original["optimizer_state_dict"]["param_groups"][0]["lr"] = 2e-5
    with pytest.raises(ValueError):
        retarget_checkpoint(original)


def test_native_lr_guard_checks_loaded_groups_not_only_configuration():
    algorithm = SimpleNamespace(schedule="fixed", learning_rate=1.5e-5,
                                optimizer=SimpleNamespace(param_groups=[{"lr": 3e-5}]))
    with pytest.raises(ValueError):
        validate_fixed_runner_lr(algorithm)
    algorithm.optimizer.param_groups[0]["lr"] = 1.5e-5
    validate_fixed_runner_lr(algorithm)
    algorithm.schedule = "adaptive"
    with pytest.raises(ValueError):
        validate_fixed_runner_lr(algorithm)


def test_unchanged_small_step_continuation_rejects_any_checkpoint_or_lr_reset():
    original = retarget_checkpoint(fixture())
    loaded = copy.deepcopy(original)
    assert compare_unchanged_checkpoint(original, loaded)["all_checkpoint_fields_equal"]
    for key in ("exp_avg", "exp_avg_sq", "step"):
        changed = copy.deepcopy(loaded)
        changed["optimizer_state_dict"]["state"][0][key] += 1
        with pytest.raises(ValueError):
            compare_unchanged_checkpoint(original, changed)
    bad = fixture()
    with pytest.raises(ValueError, match="actual1.5e-5"):
        compare_unchanged_checkpoint(bad, copy.deepcopy(bad))
    bad["optimizer_state_dict"]["state"] = {}
    with pytest.raises(ValueError, match="nonempty"):
        compare_unchanged_checkpoint(bad, copy.deepcopy(bad))
