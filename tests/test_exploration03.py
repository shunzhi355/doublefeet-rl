"""One bounded exploration-only profile and explicit effective-noise verification."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tools.exploration_checks import (
    audit_native_exploration03,
    validate_exploration03_config,
    validate_exploration03_tensors,
)
from tools.train_robustness import (
    SUPPORT_YAW_PROFILES,
    UNCHANGED_SMALL_STEP_PROFILES,
    auxiliary_evaluation_size,
    training_setup,
)


def config(**changes):
    return SimpleNamespace(
        **dict(std_type="scalar", std_range=[0.03, 0.03], learn_std=False) | changes
    )


def test_only_one_ordered_training_setting_changes_from59():
    before_seed, before = training_setup("support_yaw10_matched_control", Path("payload.usd"))
    after_seed, after = training_setup("exploration03_small_step", Path("payload.usd"))
    assert before_seed == after_seed == 117
    assert len(before) == len(after)
    assert [(a, b) for a, b in zip(before, after, strict=True) if a != b] == [
        (
            "agent.actor.distribution_cfg.std_range=[0.04,0.04]",
            "agent.actor.distribution_cfg.std_range=[0.03,0.03]",
        )
    ]
    assert [x for x in before if x.startswith("env.")] == [x for x in after if x.startswith("env.")]
    assert "agent.actor.distribution_cfg.learn_std=False" in after
    assert "agent.algorithm.learning_rate=0.000015" in after
    assert "env.rewards.core_clearance.weight=-7.0" in after
    assert "exploration03_small_step" in SUPPORT_YAW_PROFILES
    assert "exploration03_small_step" in UNCHANGED_SMALL_STEP_PROFILES
    assert auxiliary_evaluation_size("exploration03_small_step") == 512


def test_configuration_is_fixed_not_learned_or_a_range():
    c = config()
    old = copy.deepcopy(vars(c))
    validate_exploration03_config(c)
    assert vars(c) == old


@pytest.mark.parametrize(
    "changes",
    [
        dict(std_type="log"),
        dict(std_range=[0.04, 0.04]),
        dict(std_range=[0.02, 0.03]),
        dict(learn_std=True),
        dict(learn_std=0),
    ],
)
def test_wrong_config_rejected(changes):
    with pytest.raises(ValueError, match="fixed0.03"):
        validate_exploration03_config(config(**changes))


def tensors():
    return (
        torch.full((10,), 0.04),
        torch.full((512, 10), 0.03),
        torch.arange(5120, dtype=torch.float32).reshape(512, 10) / 1000,
    )


def test_effective_std_not_confused_with_unchanged_stored_parameter():
    p, s, m = tensors()
    before = [x.clone() for x in (p, s, m)]
    rng = torch.get_rng_state().clone()
    validate_exploration03_tensors(p, s, m)
    assert all(torch.equal(a, b) for a, b in zip(before, (p, s, m), strict=True))
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize(
    "mode",
    [
        "parameter03",
        "parameter_shape",
        "learned",
        "effective04",
        "effective_shape",
        "effective_nan",
        "dtype",
        "mean_shape",
        "mean_nan",
    ],
)
def test_invalid_actual_native_tensors_rejected(mode):
    p, s, m = tensors()
    if mode == "parameter03":
        p[:] = 0.03
    elif mode == "parameter_shape":
        p = p[:9]
    elif mode == "learned":
        p.requires_grad_(True)
    elif mode == "effective04":
        s[:] = 0.04
    elif mode == "effective_shape":
        s = s[:1]
    elif mode == "effective_nan":
        s[0, 0] = float("nan")
    elif mode == "dtype":
        s = s.double()
    elif mode == "mean_shape":
        m = m[:511]
    elif mode == "mean_nan":
        m[0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_exploration03_tensors(p, s, m)


@pytest.mark.parametrize("old_cache", [False, True])
def test_native_distribution_effective03_stored04_restores_cache_weights_rng(old_cache):
    native = pytest.importorskip("rsl_rl.modules.distribution")
    actor = torch.nn.Module()
    dist = native.GaussianDistribution(10, init_std=0.04, std_range=(0.03, 0.03), learn_std=False)
    actor.add_module("distribution", dist)
    _, _, mean = tensors()
    if old_cache:
        dist.update(torch.ones_like(mean))
    cached = dist._distribution
    weights = copy.deepcopy(actor.state_dict())
    rng = torch.get_rng_state().clone()
    result = audit_native_exploration03(actor, config(), mean)
    assert dist._distribution is cached
    assert result["effective_training_std"] == 0.03 and result["stored_std_parameter"] == 0.04
    assert result["native_entries_checked"] == 5120
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, weights[k]) for k, v in actor.state_dict().items())


def test_native_failure_still_restores_existing_cache():
    native = pytest.importorskip("rsl_rl.modules.distribution")
    actor = torch.nn.Module()
    dist = native.GaussianDistribution(10, init_std=0.03, std_range=(0.03, 0.03), learn_std=False)
    actor.add_module("distribution", dist)
    _, _, mean = tensors()
    dist.update(torch.ones_like(mean))
    cached = dist._distribution
    with pytest.raises(ValueError, match="stored0.04"):
        audit_native_exploration03(actor, config(), mean)
    assert dist._distribution is cached
    assert torch.equal(dist.std_param, torch.full((10,), 0.03))


@pytest.mark.parametrize(
    "task,unchanged",
    [
        ("DoubleFeet-AlignedMemoryWalk-v6", True),
        ("DoubleFeet-SupportYaw15MemoryWalk-v8", True),
        ("DoubleFeet-YawChangeMemoryWalk-v9", True),
        ("DoubleFeet-SupportYawMemoryWalk-v7", False),
    ],
)
def test_probe_flag_cannot_silently_change_old_modes(tmp_path, monkeypatch, task, unchanged):
    from tools.probe_learning_rate import main

    args = [
        "probe",
        "--source-checkpoint",
        "unused.pt",
        "--source-sha256",
        "0" * 64,
        "--checkpoint",
        "unused.pt",
        "--checkpoint-sha256",
        "0" * 64,
        "--output",
        str(tmp_path / "fresh.json"),
        "--task",
        task,
        "--audit-exploration03",
    ]
    if unchanged:
        args.append("--unchanged")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert not (tmp_path / "fresh.json").exists()


def test_exact57_parent_required_before_any_run(monkeypatch):
    from tools.train_robustness import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--profile",
            "exploration03_small_step",
            "--name",
            "never_created",
            "--num-envs",
            "512",
            "--iterations",
            "600",
            "--checkpoint",
            "unused.pt",
            "--checkpoint-sha256",
            "0" * 64,
        ],
    )
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("envs,updates", [(16, 600), (512, 599), (512, 601)])
def test_fixed512_by600_budget_enforced_before_checkpoint_io(monkeypatch, envs, updates):
    import tools.train_robustness as module

    monkeypatch.setattr(
        module, "sha", lambda p: "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--profile",
            "exploration03_small_step",
            "--name",
            "never_created",
            "--num-envs",
            str(envs),
            "--iterations",
            str(updates),
            "--checkpoint",
            "unused.pt",
            "--checkpoint-sha256",
            "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4",
            "--parent-manifest",
            "unused.json",
        ],
    )
    with pytest.raises(SystemExit):
        module.main()
