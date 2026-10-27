import importlib.util
import sys
from dataclasses import fields
from pathlib import Path

import pytest
from tools.train_robustness import auxiliary_evaluation_size, main, training_setup

PROFILE = "support_clearance_small_step"
PARENT = "a4ed8aa044e0a2e0c1e19b291031c9bb19c7b72fac6691724544e3cee313c62e"
MANIFEST = "ec7173b8a1108c1ef35de7f31a42117f61f1622cb96967de5dfec5d8f25c95db"


def test_only_clearance_weight_and_seed_change_from55():
    before_seed, before = training_setup("support_yaw_small_step", Path("payload.usd"))
    after_seed, after = training_setup(PROFILE, Path("payload.usd"))
    assert before_seed == 114 and after_seed == 115
    assert len(before) == len(after)
    assert [(a, b) for a, b in zip(before, after, strict=True) if a != b] == [
        ("env.rewards.core_clearance.weight=-6.0", "env.rewards.core_clearance.weight=-7.0")]
    assert auxiliary_evaluation_size(PROFILE) == 512


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_exact_research_parent_required_before_creating_run(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs",
                                    "--profile", PROFILE, *extra])
    with pytest.raises(SystemExit):
        main()


def test_reject_wrong_parent_manifest_before_any_io(monkeypatch, capsys):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: "0"*64)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT,
        "--parent-manifest", "unused.json", "--num-envs", "512", "--iterations", "600"])
    with pytest.raises(SystemExit):
        main()
    assert "exact reviewed round55" in capsys.readouterr().err


@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 300), (512, 601)])
def test_budget_is_bounded_before_any_run_is_created(monkeypatch, capsys, envs, updates):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT,
        "--parent-manifest", "unused.json", "--num-envs", str(envs), "--iterations", str(updates)])
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_only_one_reward_weight_changes_and_formal_v5_unchanged():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

    configs = []
    agents = []
    for profile in ("support_yaw_small_step", PROFILE):
        _, settings = training_setup(profile, Path("payload.usd"))
        cfg, agent = resolve_task_config("DoubleFeet-SupportYawMemoryWalk-v7",
            "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *settings])
        cfg.validate()
        configs.append(cfg)
        agents.append(agent)
    before, after = configs
    assert_cfg_equal(*agents)
    for field in fields(before):
        if field.name != "rewards":
            assert_cfg_equal(getattr(before, field.name), getattr(after, field.name))
    for field in fields(before.rewards):
        a, b = getattr(before.rewards, field.name), getattr(after.rewards, field.name)
        if field.name == "core_clearance":
            assert a.weight == -6.0 and b.weight == -7.0
            for item in fields(a):
                if item.name != "weight":
                    assert_cfg_equal(getattr(a, item.name), getattr(b, item.name))
        else:
            assert_cfg_equal(a, b)
    assert after.rewards.yaw_error.func is support_yaw_error
    assert after.rewards.yaw_error.weight == -5.0
    assert after.rewards.yaw_error.params["extra_fraction"] == 0.1
    formal, _ = resolve_task_config("DoubleFeet-MemoryRobustWalk-v5", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
    assert formal.rewards.yaw_error.func is not support_yaw_error
