import importlib.util
import sys
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path

import pytest
import torch
from tools.train_robustness import auxiliary_evaluation_size, main, training_setup

from doublefeet_rl.gait_math import yaw_tracking_cost
from doublefeet_rl.support_yaw import support_yaw_cost

PROFILE = "support_yaw_small_step"
PARENT = "bff67e8cce865c1ae51559caa28099ed7829303b7d49499cde6d323c06aa06e1"
MANIFEST = "8b511bad490e0796690db0477bc81e89674e6b0ab81dca6767a4eb1c2831c752"


def assert_cfg_equal(a, b):
    """Compare every setting; copied dataclass MISSING sentinels have distinct identities."""
    assert type(a) is type(b)
    if isinstance(a, type(MISSING)):
        return
    if is_dataclass(a):
        for field in fields(a):
            assert_cfg_equal(getattr(a, field.name), getattr(b, field.name))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_cfg_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_cfg_equal(x, y)
    else:
        assert a == b


def test_config_comparison_normalizes_only_missing_sentinels_not_setting_changes():
    from copy import deepcopy

    original = {"missing": MISSING, "nested": [{"lr": 1.5e-5, "actor": [128, 128, 128]}]}
    copied = deepcopy(original)
    assert_cfg_equal(original, copied)
    copied["nested"][0]["lr"] = 3e-5
    with pytest.raises(AssertionError):
        assert_cfg_equal(original, copied)
    with pytest.raises(AssertionError):
        assert_cfg_equal(MISSING, None)


def test_cost_is_bounded_and_symmetric_and_never_discounts_existing_penalty():
    error = torch.linspace(-0.5, 0.5, 101)
    loads = torch.stack((torch.linspace(0, 10, 101), torch.linspace(10, 0, 101)), -1)
    desired = torch.stack((torch.linspace(0, 1, 101), torch.linspace(1, 0, 101)), -1)
    old = yaw_tracking_cost(error, 0.06)
    snapshots = [t.clone() for t in (error, loads, desired)]
    rng = torch.get_rng_state().clone()
    new = support_yaw_cost(error, loads, desired)
    assert (new >= old).all() and (new <= old * 1.1).all()
    assert torch.equal(new, support_yaw_cost(-error, loads.flip(-1), desired.flip(-1)))
    assert torch.equal(old, support_yaw_cost(error, loads, desired, extra_fraction=0))
    assert torch.equal(rng, torch.get_rng_state())
    for actual, before in zip((error, loads, desired), snapshots, strict=True):
        assert torch.equal(actual, before)


def test_double_support_forecast_cannot_be_removed_by_unloading_contact():
    error = torch.full((4,), 0.06)
    loads = torch.tensor([[0., 0.], [10., 0.], [10., 10.], [0., 0.]])
    desired = torch.tensor([[1., 1.], [1., 0.], [1., 0.], [1., 0.]])
    torch.testing.assert_close(support_yaw_cost(error, loads, desired),
                               torch.tensor([1.1, 1., 1.1, 1.]))


@pytest.mark.parametrize("bad", [-0.01, 0.1001, float("nan"), float("inf")])
def test_reject_unbounded_gain(bad):
    with pytest.raises(ValueError):
        support_yaw_cost(torch.zeros(1), torch.zeros(1, 2), torch.zeros(1, 2), extra_fraction=bad)


def test_reject_wrong_foot_shape():
    with pytest.raises(ValueError):
        support_yaw_cost(torch.zeros(2), torch.zeros(2, 3), torch.zeros(2, 3))


def test_new_profile_retains_54_settings_auxiliary_and_only_selects_new_seed():
    old = training_setup("upper_gyro_rehearsal_small_step", Path("payload.usd"))
    new = training_setup(PROFILE, Path("payload.usd"))
    assert old[0] == 113 and new[0] == 114 and old[1] == new[1]
    assert auxiliary_evaluation_size(PROFILE) == 512


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_exact_parent_required_before_creating_run(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs",
                                    "--profile", PROFILE, *extra])
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 300), (512, 601)])
def test_budget_cannot_change(monkeypatch, capsys, envs, updates):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT,
        "--parent-manifest", "unused.json", "--num-envs", str(envs), "--iterations", str(updates)])
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_task_changes_only_yaw_reward_and_keeps_formal_v5_unchanged():
    from dataclasses import fields

    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

    _, settings = training_setup(PROFILE, Path("payload.usd"))
    old, old_agent = resolve_task_config(
        "DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *settings])
    new, new_agent = resolve_task_config(
        "DoubleFeet-SupportYawMemoryWalk-v7", "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *settings])
    new.validate()
    for field in fields(old):
        if field.name != "rewards":
            assert getattr(old, field.name) == getattr(new, field.name), field.name
    assert_cfg_equal(old_agent, new_agent)
    for field in fields(old.rewards):
        a, b = getattr(old.rewards, field.name), getattr(new.rewards, field.name)
        if field.name != "yaw_error":
            assert a == b, field.name
        else:
            assert a.weight == b.weight == -5.0
            assert b.func is support_yaw_error and a.func is not b.func
            assert b.params["tolerance"] == a.params["tolerance"] == 0.06
            assert b.params["extra_fraction"] == 0.1 and b.params["lead_steps"] == 1
            assert b.params["sensor_cfg"] == new.rewards.support.params["sensor_cfg"]
    formal, _ = resolve_task_config("DoubleFeet-MemoryRobustWalk-v5", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
    assert formal.rewards.yaw_error.func is not support_yaw_error
