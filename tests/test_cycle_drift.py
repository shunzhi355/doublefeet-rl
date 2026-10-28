import importlib.util
import sys
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from doublefeet_rl.cycle_drift import CycleMeanError, cycle_drift_cost


def test_cycle_drift_training_requires_review_before_any_file_or_simulator_access(monkeypatch):
    from tools.train_distributed_payload import main

    monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", "--contrast-review", "unused",
                                     "--native-test-log", "unused", "--cycle-drift"])
    with pytest.raises(SystemExit):
        main()


def test_native_reward_probe_rejects_existing_output_before_simulator_import(tmp_path, monkeypatch):
    from tools.probe_cycle_drift import main

    output = tmp_path / "existing.json"
    output.touch()
    monkeypatch.setattr(sys, "argv", ["probe", "--checkpoint", "unused", "--checkpoint-sha256",
                                     "unused", "--output", str(output)])
    with pytest.raises(SystemExit):
        main()


def test_stronger_weight_requires_complete67_review_before_file_access(monkeypatch):
    from tools.train_distributed_payload import main

    monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", "--contrast-review", "unused",
                                     "--native-test-log", "unused", "--cycle-drift",
                                     "--cycle-drift-weight=-1"])
    with pytest.raises(SystemExit):
        main()


def test_cycle_mean_rejects_bias_but_preserves_periodic_weight_transfer():
    window = CycleMeanError(4, dtype=torch.float64)
    bias = torch.tensor([0., .003, -.006, .03], dtype=torch.float64)
    phase = torch.tensor([0., .7, 1.3, 2.4], dtype=torch.float64)
    moving = torch.ones(4, dtype=torch.bool)
    rng = torch.get_rng_state().clone()
    for tick in range(1, 501):
        error = .15 * torch.sin(2 * torch.pi * tick / 50 + phase) + bias
        mean = window.update(error, tick)
        cost = cycle_drift_cost(mean, window.count, moving)
        if tick < 50:
            assert not cost.any()
        else:
            torch.testing.assert_close(mean, bias, atol=1e-15, rtol=0)
            torch.testing.assert_close(cost, torch.tensor([0., 1., 4., 25.], dtype=cost.dtype),
                                       atol=1e-12, rtol=0)
        assert not cycle_drift_cost(mean, window.count, ~moving).any()
    assert torch.equal(rng, torch.get_rng_state())


def test_subset_reset_isolated_and_duplicate_audits_do_not_add_samples():
    window = CycleMeanError(3)
    for step in range(1, 71):
        window.update(torch.tensor([1., 2., 3.]), step)
    before = window.history.clone(), window.count.clone(), window.mean.clone(), window.index
    window.update(torch.tensor([-99., -99., -99.]), 70)
    assert all(torch.equal(a, b) for a, b in zip(
        (window.history, window.count, window.mean), before[:3], strict=True
    ))
    assert window.index == before[3]
    window.reset(torch.tensor([1]))
    assert not window.history[:, 1].any() and window.count.tolist() == [50, 0, 50]
    assert window.mean.tolist() == [1, 0, 3]
    window.update(torch.ones(3), 70)
    assert window.count.tolist() == [50, 0, 50]
    for step in range(71, 121):
        window.update(torch.tensor([1., -2., 3.]), step)
    assert window.mean.tolist() == [1, -2, 3] and window.count.tolist() == [50, 50, 50]
    window.reset()
    assert not window.history.any() and not window.count.any() and not window.mean.any()


def test_wrong_shape_dtype_and_reversed_clock_rejected():
    window = CycleMeanError(2)
    with pytest.raises(ValueError):
        window.update(torch.zeros(3), 1)
    with pytest.raises(ValueError):
        window.update(torch.zeros(2, dtype=torch.float64), 1)
    window.update(torch.zeros(2), 10)
    with pytest.raises(ValueError):
        window.update(torch.zeros(2), 9)


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_v12_only_adds_one_reward_preserves_all_settings_and_old_tasks():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal
    from tools.train_distributed_payload import setup

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.cycle_drift_reward import CycleLateralDrift

    settings = ["physics=newton_mjwarp", *setup(Path("full.usd"))[1]]
    old, old_agent = resolve_task_config("DoubleFeet-InertiaMixtureMemoryWalk-v11",
                                       "rsl_rl_cfg_entry_point", overrides=settings)
    new, agent = resolve_task_config("DoubleFeet-CycleDriftMemoryWalk-v12",
                                   "rsl_rl_cfg_entry_point", overrides=settings)
    assert_cfg_equal(old_agent, agent)
    for field in fields(old):
        if field.name != "rewards":
            assert_cfg_equal(getattr(old, field.name), getattr(new, field.name))
    assert set(vars(new.rewards)) == set(vars(old.rewards)) | {"cycle_lateral_drift"}
    for name, value in vars(old.rewards).items():
        assert_cfg_equal(value, getattr(new.rewards, name))
    assert new.rewards.cycle_lateral_drift.func is CycleLateralDrift
    assert new.rewards.cycle_lateral_drift.weight == -.25
    assert not new.rewards.cycle_lateral_drift.params
    from copy import deepcopy

    expected = deepcopy(new)
    expected.rewards.cycle_lateral_drift.weight = -1.
    strong, _ = resolve_task_config("DoubleFeet-CycleDriftMemoryWalk-v12",
                                   "rsl_rl_cfg_entry_point", overrides=[
                                       *settings, "env.rewards.cycle_lateral_drift.weight=-1.0"
                                   ])
    assert_cfg_equal(expected, strong)
    assert new.rewards.cycle_lateral_drift.weight == -.25
    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-SupportYawMemoryWalk-v7",
                 "DoubleFeet-InertiaMixtureMemoryWalk-v11"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
        assert not hasattr(cfg.rewards, "cycle_lateral_drift")
