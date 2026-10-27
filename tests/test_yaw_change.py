import importlib.util
import sys
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from tools.train_robustness import (
    FULL_GYRO_PROFILES,
    SUPPORT_YAW_PROFILES,
    UNCHANGED_SMALL_STEP_PROFILES,
    auxiliary_evaluation_size,
    main,
    training_setup,
)

from doublefeet_rl.yaw_change import YawChangeHistory, yaw_change_cost

PROFILE = "yaw_change_small_step"
TASK = "DoubleFeet-YawChangeMemoryWalk-v9"
PARENT = "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4"
MANIFEST = "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cost_fixed_formula_bounded_symmetric_readonly_rng(dtype):
    a = torch.tensor([0., .02, -.04, .1, 1e6], dtype=dtype)
    b = torch.zeros_like(a)
    snapshots = a.clone(), b.clone()
    rng = torch.get_rng_state().clone()
    cost = yaw_change_cost(a, b)
    torch.testing.assert_close(cost, torch.tensor([0., 1., 4., 25., 25.], dtype=dtype))
    assert torch.equal(cost, yaw_change_cost(-a, -b))
    assert torch.equal(cost, yaw_change_cost(b, a))
    assert torch.isfinite(cost).all() and (cost >= 0).all() and (cost <= 25).all()
    assert torch.equal(a, snapshots[0]) and torch.equal(b, snapshots[1])
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(TypeError):
        yaw_change_cost(a, b, tolerance=.04)


@pytest.mark.parametrize("a,b", [(torch.zeros(2, 2), torch.zeros(2, 2)),
                                 (torch.zeros(2), torch.zeros(3))])
def test_cost_shape_guard(a, b):
    with pytest.raises(ValueError):
        yaw_change_cost(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_history_initial_difference_cache_and_no_input_or_rng_mutation(dtype):
    velocity = torch.tensor([1., -1., .3], dtype=dtype)
    steps = torch.tensor([0, 2, 9])
    history = YawChangeHistory(velocity)
    rng = torch.get_rng_state().clone()
    snapshots = velocity.clone(), steps.clone()
    assert not history.update(velocity, steps).any()
    velocity2 = velocity + torch.tensor([.02, -.04, .1], dtype=dtype)
    value = history.update(velocity2, steps + 1)
    torch.testing.assert_close(value, torch.tensor([1., 4., 25.], dtype=dtype))
    assert torch.equal(history.update(velocity2, steps + 1), value)
    assert torch.equal(history.previous, velocity2)
    # Returned costs do not alias history, nor does history alias input views.
    value.zero_()
    assert history.cached[0] > .99
    assert torch.equal(velocity, snapshots[0]) and torch.equal(steps, snapshots[1])
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("ids", [[0], torch.tensor([0]), slice(0, 1)])
def test_partial_reset_no_cross_episode_jump_and_other_envs_not_reset(ids):
    history = YawChangeHistory(torch.zeros(3))
    history.update(torch.tensor([5., 0., 0.]), torch.ones(3, dtype=torch.long))
    history.reset(ids)
    result = history.update(torch.tensor([-5., .02, .04]), torch.tensor([1, 2, 2]))
    torch.testing.assert_close(result, torch.tensor([0., 1., 4.]))
    # Reset first sample is discarded even if episode number equals previous one.
    result = history.update(torch.tensor([-5.02, .04, .04]), torch.tensor([2, 3, 3]))
    torch.testing.assert_close(result, torch.tensor([1., 1., 0.]), atol=1e-5, rtol=1e-5)
    history.reset()
    assert not history.ready.any() and not history.cached.any() and (history.steps == -1).all()
    assert not history.update(torch.ones(3) * 100, torch.zeros(3, dtype=torch.long)).any()


def test_only_changed_episode_steps_update_history_and_input_shapes_guarded():
    history = YawChangeHistory(torch.zeros(2))
    history.update(torch.zeros(2), torch.zeros(2, dtype=torch.long))
    first = history.update(torch.tensor([.02, .04]), torch.tensor([1, 1]))
    second = history.update(torch.tensor([.04, .04]), torch.tensor([2, 1]))
    torch.testing.assert_close(first, torch.tensor([1., 4.]))
    torch.testing.assert_close(second, torch.tensor([1., 4.]))
    with pytest.raises(ValueError):
        history.update(torch.zeros(3), torch.zeros(3, dtype=torch.long))
    with pytest.raises(ValueError):
        YawChangeHistory(torch.zeros(2, 2))
    with pytest.raises(ValueError):
        YawChangeHistory(torch.zeros(2, dtype=torch.long))


def test_equal_amplitude_high_frequency_has_larger_cost_without_command_input():
    t = torch.arange(5000, dtype=torch.float64) * .02
    low, high = (.01 * torch.sin(2 * torch.pi * f * t) for f in (1, 9))
    ratio = yaw_change_cost(high[1:], high[:-1]).mean() / yaw_change_cost(low[1:], low[:-1]).mean()
    assert 72 < ratio < 74
    # Constant turning rate is not penalized; command changes are not read here.
    assert not yaw_change_cost(torch.ones(10) * .12, torch.ones(10) * .12).any()


def test_same57parent_seed117_settings_and_budget_cohort_contract():
    expected = training_setup("support_yaw10_matched_control", Path("payload.usd"))
    actual = training_setup(PROFILE, Path("payload.usd"))
    assert actual == expected and actual[0] == 117
    assert actual[1].count("env.rewards.core_clearance.weight=-7.0") == 1
    assert all(PROFILE in group for group in (
        FULL_GYRO_PROFILES, SUPPORT_YAW_PROFILES, UNCHANGED_SMALL_STEP_PROFILES))
    assert auxiliary_evaluation_size(PROFILE) == 512


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_exact_parent_required_before_io(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs",
                                    "--profile", PROFILE, *extra])
    with pytest.raises(SystemExit):
        main()


def test_exact_manifest_required_before_io(monkeypatch, capsys):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: "0"*64)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT, "--parent-manifest", "unused",
        "--num-envs", "512", "--iterations", "600"])
    with pytest.raises(SystemExit):
        main()
    assert "exact reviewed round57" in capsys.readouterr().err


@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 300), (512, 601)])
def test_fixed_budget_before_io(monkeypatch, capsys, envs, updates):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT, "--parent-manifest", "unused",
        "--num-envs", str(envs), "--iterations", str(updates)])
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


@pytest.mark.parametrize("module", ["tools.probe_robustness", "tools.probe_learning_rate"])
def test_task_accepted_by_all_native_probe_clis(module, tmp_path, monkeypatch, capsys):
    import importlib
    output = tmp_path / "existing.json"
    output.touch()
    extra = ([] if module.endswith("probe_robustness") else ["--source-checkpoint", "unused",
        "--source-sha256", PARENT, "--checkpoint", "unused", "--checkpoint-sha256", PARENT])
    monkeypatch.setattr(sys, "argv", ["probe", "--task", TASK, "--output", str(output), *extra])
    with pytest.raises(SystemExit):
        importlib.import_module(module).main()
    error = capsys.readouterr().err
    assert "fresh output" in error.lower() and "invalid choice" not in error


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_config_only_adds_reward_preserves_all_settings_and_old_tasks():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.yaw_change_reward import BodyYawChange

    _, setup = training_setup(PROFILE, Path("payload.usd"))
    old, old_agent = resolve_task_config("DoubleFeet-SupportYawMemoryWalk-v7",
        "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *setup])
    new, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *setup])
    old.validate()
    new.validate()
    assert_cfg_equal(old_agent, agent)
    for field in fields(old):
        if field.name != "rewards":
            assert_cfg_equal(getattr(old, field.name), getattr(new, field.name))
    assert set(vars(new.rewards)) == set(vars(old.rewards)) | {"yaw_change"}
    for name, value in vars(old.rewards).items():
        assert_cfg_equal(value, getattr(new.rewards, name))
    assert new.rewards.yaw_change.func is BodyYawChange
    assert new.rewards.yaw_change.weight == -.1 and not new.rewards.yaw_change.params
    assert new.rewards.core_clearance.weight == -7.
    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-MemoryRobustLineFollow-v5",
                 "DoubleFeet-AlignedMemoryWalk-v6", "DoubleFeet-SupportYawMemoryWalk-v7",
                 "DoubleFeet-SupportYaw15MemoryWalk-v8"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                     overrides=["physics=newton_mjwarp"])
        assert not hasattr(cfg.rewards, "yaw_change")
