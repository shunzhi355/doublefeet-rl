"""Bound round59 to the missing same-parent/same-seed v7 control of58r2."""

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

PROFILE = "support_yaw10_matched_control"
PARENT = "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4"
MANIFEST = "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747"


def test_identical_seed117_and_ordered_settings_to58r2_all_guards():
    seed, settings = training_setup(PROFILE, Path("payload.usd"))
    assert (seed, settings) == training_setup("support_yaw15_small_step", Path("payload.usd"))
    assert seed == 117
    assert settings == training_setup("support_clearance_continue", Path("payload.usd"))[1]
    assert all(PROFILE in group for group in (
        FULL_GYRO_PROFILES, SUPPORT_YAW_PROFILES, UNCHANGED_SMALL_STEP_PROFILES))
    assert auxiliary_evaluation_size(PROFILE) == 512
    settings.append("mutation")
    assert "mutation" not in training_setup(PROFILE, Path("payload.usd"))[1]
    assert "mutation" not in training_setup("support_yaw15_small_step", Path("payload.usd"))[1]


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_exact_parent_required_before_io(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
                                    *extra])
    with pytest.raises(SystemExit):
        main()


def test_wrong_manifest_rejected_before_io(monkeypatch, capsys):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: "0"*64)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT, "--parent-manifest", "unused",
        "--num-envs", "512", "--iterations", "600"])
    with pytest.raises(SystemExit):
        main()
    assert "exact reviewed round57" in capsys.readouterr().err


@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 300), (512, 601)])
def test_fixed600_update512_env_budget_before_io(monkeypatch, capsys, envs, updates):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT, "--parent-manifest", "unused",
        "--num-envs", str(envs), "--iterations", str(updates)])
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_control_preserves_entire57_config_and_agent():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.support_yaw_reward import support_yaw_error

    configs = []
    for profile in ("support_clearance_continue", PROFILE):
        _, settings = training_setup(profile, Path("payload.usd"))
        cfg, agent = resolve_task_config("DoubleFeet-SupportYawMemoryWalk-v7",
            "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *settings])
        cfg.validate()
        configs.append((cfg, agent))
    assert_cfg_equal(configs[0][0], configs[1][0])
    assert_cfg_equal(configs[0][1], configs[1][1])
    cfg = configs[1][0]
    assert cfg.rewards.yaw_error.func is support_yaw_error
    assert cfg.rewards.yaw_error.params["extra_fraction"] == 0.1
    assert cfg.rewards.yaw_error.weight == -5.0
    assert cfg.rewards.core_clearance.weight == -7.0
