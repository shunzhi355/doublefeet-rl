import importlib.util
import sys
from pathlib import Path

import pytest
from tools.train_robustness import (
    FULL_GYRO_PROFILES,
    UNCHANGED_SMALL_STEP_PROFILES,
    auxiliary_evaluation_size,
    main,
    training_setup,
)

PARENT = "598282fb62e463b182da780bf2d72be85f9187368ab6dcd5d45dd4bc09d07799"
MANIFEST = "06dcd9a740622075e2719f1fe69f9f2b4a5901f90a8ce19d6f0712dd5fd75eef"
PROFILE = "upper_gyro_rehearsal_small_step"


def test_rehearsal_changes_seed_only_not_any_training_setting():
    usd = Path("payload.usd")
    old = training_setup("upper_gyro_small_step", usd)
    new = training_setup(PROFILE, usd)
    assert old[0] == 111 and new[0] == 113
    assert new[1] == old[1]
    assert len({s.split("=", 1)[0] for s in new[1]}) == len(new[1])
    assert PROFILE in FULL_GYRO_PROFILES and PROFILE in UNCHANGED_SMALL_STEP_PROFILES
    assert auxiliary_evaluation_size(PROFILE) == 512
    assert auxiliary_evaluation_size("upper_gyro_small_step") == 16
    assert auxiliary_evaluation_size("half_gyro_small_step") == 512
    assert auxiliary_evaluation_size("three_quarter_gyro_small_step") == 512


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "unused", "--checkpoint-sha256", "0"*64]])
def test_rehearsal_requires_exact_parent_before_creating_run(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs",
                                    "--profile", PROFILE, *extra])
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 300), (512, 601)])
def test_rehearsal_rejects_changed_budget_before_loading_checkpoint(monkeypatch, capsys,
                                                                 envs, updates):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(sys, "argv", [
        "train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT,
        "--parent-manifest", "unused.json", "--num-envs", str(envs),
        "--iterations", str(updates),
    ])
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


def test_rehearsal_rejects_wrong_parent_manifest_before_checkpoint_load(monkeypatch, capsys):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: "0"*64)
    monkeypatch.setattr(sys, "argv", [
        "train", "--name", "never_runs", "--profile", PROFILE,
        "--checkpoint", "unused", "--checkpoint-sha256", PARENT,
        "--parent-manifest", "unused.json", "--num-envs", "512",
    ])
    with pytest.raises(SystemExit):
        main()
    assert "exact reviewed round51 parent" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_rehearsal_configuration_keeps_full_gyro_and_existing_physics():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    _, settings = training_setup(PROFILE, Path("payload.usd"))
    cfg, agent = resolve_task_config("DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *settings])
    cfg.validate()
    assert cfg.upper_gyro_lag_focus is True
    assert cfg.upper_gyro_lag_half_focus is False
    assert cfg.upper_gyro_lag_three_quarter_focus is False
    assert cfg.endpoint_imu_action_lag_focus is True and cfg.nominal_fraction == .25
    assert agent.algorithm.learning_rate == 1.5e-5
    assert cfg.rewards.yaw_error.weight == -5.0
