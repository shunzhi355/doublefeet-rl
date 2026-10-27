import importlib.util
import sys
from pathlib import Path

import pytest
from tools.train_robustness import (
    FULL_GYRO_PROFILES,
    SUPPORT_YAW_PROFILES,
    UNCHANGED_SMALL_STEP_PROFILES,
    auxiliary_evaluation_size,
    main,
    training_setup,
)

PROFILE = "support_clearance_continue"
PARENT = "5f222eeb172c3433eea55994f7854c2b341fa28a8338f3265faeffd5c57890f4"
MANIFEST = "d4fb25f4db06d30f59e1b792ec38b6c62ab44344a9cfda213b226ac530516452"


def test_only_seed_changes_from56_and_all_small_step_guards_apply():
    before_seed, before = training_setup("support_clearance_small_step", Path("payload.usd"))
    after_seed, after = training_setup(PROFILE, Path("payload.usd"))
    assert before_seed == 115 and after_seed == 116 and before == after
    assert after.count("env.rewards.core_clearance.weight=-7.0") == 1
    assert all(PROFILE in group for group in (
        FULL_GYRO_PROFILES, SUPPORT_YAW_PROFILES, UNCHANGED_SMALL_STEP_PROFILES))
    assert auxiliary_evaluation_size(PROFILE) == 512


def test_configuration_calls_do_not_share_mutable_lists():
    _, settings = training_setup(PROFILE, Path("payload.usd"))
    settings.append("unexpected")
    assert "unexpected" not in training_setup(PROFILE, Path("payload.usd"))[1]
    previous = training_setup("support_clearance_small_step", Path("payload.usd"))[1]
    assert "unexpected" not in previous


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
    assert "exact reviewed round56" in capsys.readouterr().err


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
def test_native_environment_agent_and_all_rewards_identical_to56():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

    configs = []
    for profile in ("support_clearance_small_step", PROFILE):
        _, settings = training_setup(profile, Path("payload.usd"))
        cfg, agent = resolve_task_config("DoubleFeet-SupportYawMemoryWalk-v7",
            "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *settings])
        cfg.validate()
        configs.append((cfg, agent))
    assert_cfg_equal(configs[0][0], configs[1][0])
    assert_cfg_equal(configs[0][1], configs[1][1])
    after = configs[1][0]
    assert after.rewards.core_clearance.weight == -7.0
    assert after.rewards.yaw_error.func is support_yaw_error
    assert after.rewards.yaw_error.weight == -5.0
    assert after.rewards.yaw_error.params["extra_fraction"] == 0.1
    formal, _ = resolve_task_config("DoubleFeet-MemoryRobustWalk-v5", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
    assert formal.rewards.yaw_error.func is not support_yaw_error
