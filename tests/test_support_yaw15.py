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

from doublefeet_rl.gait_math import yaw_tracking_cost
from doublefeet_rl.support_yaw import support_yaw_cost
from doublefeet_rl.support_yaw15 import support_yaw15_cost

PROFILE = "support_yaw15_small_step"
PARENT = "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4"
MANIFEST = "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fixed15_is_bounded_symmetric_and_read_only(dtype):
    error = torch.linspace(-0.5, 0.5, 101, dtype=dtype)
    force = torch.stack((torch.linspace(0, 10, 101, dtype=dtype),
                         torch.linspace(10, 0, 101, dtype=dtype)), -1)
    desired = torch.stack((torch.linspace(0, 1, 101, dtype=dtype),
                           torch.linspace(1, 0, 101, dtype=dtype)), -1)
    old = support_yaw_cost(error, force, desired)
    base = yaw_tracking_cost(error, 0.06)
    inputs = [x.clone() for x in (error, force, desired)]
    rng = torch.get_rng_state().clone()
    value = support_yaw15_cost(error, force, desired)
    assert (value >= old).all() and (value >= base).all()
    assert (value <= base * 1.15).all()
    # Ratio compares two separately rounded costs. This is not a score/gate tolerance:
    # the absolute1.15 cap above is exact and unchanged for both float dtypes.
    roundoff = 4 * torch.finfo(dtype).eps * base.abs()
    assert (value <= old * (1.15 / 1.1) + roundoff).all()
    assert torch.equal(value, support_yaw15_cost(-error, force.flip(-1), desired.flip(-1)))
    assert torch.equal(rng, torch.get_rng_state())
    for current, before in zip((error, force, desired), inputs, strict=True):
        assert torch.equal(current, before)


def test_fixed15_formula_and_no_unloading_shortcut_or_extra_cap():
    error = torch.tensor([0.06, 0.06, 0.06, 0.06, 100.])
    force = torch.tensor([[0., 0.], [10., 0.], [10., 10.], [0., 0.], [10., 10.]])
    desired = torch.tensor([[1., 1.], [1., 0.], [1., 0.], [1., 0.], [1., 1.]])
    torch.testing.assert_close(support_yaw15_cost(error, force, desired),
                               torch.tensor([1.15, 1., 1.15, 1., 28.75]))
    with pytest.raises(TypeError):
        support_yaw15_cost(error, force, desired, extra_fraction=0.2)


@pytest.mark.parametrize("bad", [-0.01, 0.1001, 0.15, float("nan"), float("inf")])
def test_legacy_v7_gain_guard_not_relaxed(bad):
    with pytest.raises(ValueError):
        support_yaw_cost(torch.zeros(1), torch.zeros(1, 2), torch.zeros(1, 2),
                         extra_fraction=bad)


def test_shape_check_preserved():
    with pytest.raises(ValueError):
        support_yaw15_cost(torch.zeros(2), torch.zeros(2, 3), torch.zeros(2, 3))


def test_settings_identical_to57_new_seed_full_guards_and512_auxiliary():
    old_seed, old = training_setup("support_clearance_continue", Path("payload.usd"))
    seed, settings = training_setup(PROFILE, Path("payload.usd"))
    assert old_seed == 116 and seed == 117 and old == settings
    assert settings.count("env.rewards.core_clearance.weight=-7.0") == 1
    assert all(PROFILE in group for group in (
        FULL_GYRO_PROFILES, SUPPORT_YAW_PROFILES, UNCHANGED_SMALL_STEP_PROFILES))
    assert auxiliary_evaluation_size(PROFILE) == 512
    settings.append("mutation")
    assert "mutation" not in training_setup(PROFILE, Path("payload.usd"))[1]
    assert "mutation" not in training_setup("support_clearance_continue", Path("payload.usd"))[1]


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_parent_required_before_io(monkeypatch, extra):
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


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_v8_changes_only_support_yaw_reward_and_preserves_older_tasks():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.support_yaw15_reward import support_yaw15_error
    from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

    _, settings = training_setup(PROFILE, Path("payload.usd"))
    old, old_agent = resolve_task_config("DoubleFeet-SupportYawMemoryWalk-v7",
        "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *settings])
    new, agent = resolve_task_config("DoubleFeet-SupportYaw15MemoryWalk-v8",
        "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *settings])
    old.validate()
    new.validate()
    assert_cfg_equal(old_agent, agent)
    for field in fields(old):
        if field.name != "rewards":
            assert_cfg_equal(getattr(old, field.name), getattr(new, field.name))
    for field in fields(old.rewards):
        a, b = getattr(old.rewards, field.name), getattr(new.rewards, field.name)
        if field.name != "yaw_error":
            assert_cfg_equal(a, b)
        else:
            assert a.func is support_yaw_error and b.func is support_yaw15_error
            assert a.weight == b.weight == -5.0
            assert a.params["extra_fraction"] == 0.1 and "extra_fraction" not in b.params
            assert {k: v for k, v in a.params.items() if k != "extra_fraction"} == b.params
            assert b.params["lead_steps"] == 1 and b.params["tolerance"] == 0.06
    assert new.rewards.core_clearance.weight == -7.0
    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-AlignedMemoryWalk-v6"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                     overrides=["physics=newton_mjwarp"])
        assert cfg.rewards.yaw_error.func is not support_yaw15_error
