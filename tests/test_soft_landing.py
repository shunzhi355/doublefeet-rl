import importlib.util
import sys
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from tools.train_robustness import (
    SOFT_LANDING_PROFILES,
    SUPPORT_YAW_PROFILES,
    UNCHANGED_SMALL_STEP_PROFILES,
    auxiliary_evaluation_size,
    main,
    training_setup,
)

from doublefeet_rl.landing import corner_vertical_states, soft_landing_cost

TASK = "DoubleFeet-SoftLandingMemoryWalk-v10"
PARENT = "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872"
MANIFEST = "fce7d1a8c42b6a3ea1084fd2cd4c460617983c25e2c208aa63589922a69260d5"


def test_bounded_native_probe_refuses_overwrite_before_loading_simulator(tmp_path, monkeypatch):
    from tools.probe_soft_landing import main as probe

    p = tmp_path / "existing.json"
    p.touch()
    monkeypatch.setattr(sys, "argv", ["probe", "--checkpoint", "unused",
                                     "--checkpoint-sha256", PARENT, "--output", str(p)])
    with pytest.raises(SystemExit):
        probe()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bounded_fixed_formula_only_downward_near_ground_and_moving(dtype):
    h = torch.zeros(5, 2, 4, dtype=dtype)
    v = torch.tensor([0, -0.04, -0.08, -1e6, 0.2], dtype=dtype)[:, None, None].expand_as(h)
    moving = torch.ones(5, dtype=torch.bool)
    before = h.clone(), v.clone(), moving.clone(), torch.get_rng_state().clone()
    result = soft_landing_cost(h, v, moving)
    torch.testing.assert_close(result, torch.tensor([0, 0, 2, 50, 0], dtype=dtype))
    assert not soft_landing_cost(h, v, ~moving).any()
    torch.testing.assert_close(
        soft_landing_cost(h + 0.006, v, moving), result * torch.exp(torch.tensor(-1.0, dtype=dtype))
    )
    assert torch.equal(soft_landing_cost(h - 0.001, v, moving), result)
    assert (soft_landing_cost(h + 0.06, v, moving) < 1e-40).all()
    for x, y in zip((h, v, moving, torch.get_rng_state()), before, strict=True):
        assert torch.equal(x, y)
    with pytest.raises(TypeError):
        soft_landing_cost(h, v, moving, allowance=0.08)


@pytest.mark.parametrize("mode", ["feet", "corners", "velocity", "moving_shape", "moving_dtype"])
def test_cost_contract_guard(mode):
    h, v, m = torch.zeros(3, 2, 4), torch.zeros(3, 2, 4), torch.ones(3, dtype=torch.bool)
    if mode == "feet":
        h = h[:, :1]
    elif mode == "corners":
        h = h[:, :, :3]
    elif mode == "velocity":
        v = v[:2]
    elif mode == "moving_shape":
        m = m[:2]
    else:
        m = m.float()
    with pytest.raises(ValueError):
        soft_landing_cost(h, v, m)


def geometry(dtype=torch.float64):
    height, vz = torch.full((3, 2), 0.01, dtype=dtype), torch.full((3, 2), -0.08, dtype=dtype)
    x = torch.tensor([1.0, 0.0, 0.0], dtype=dtype).expand(3, 2, 3).clone()
    y = torch.tensor([0.0, 1.0, 0.0], dtype=dtype).expand_as(x).clone()
    omega = torch.tensor([2.0, 3.0, 4.0], dtype=dtype).expand_as(x).clone()
    size = torch.tensor([[0.11, 0.074], [0.11, 0.074]], dtype=dtype)
    return height, vz, x, y, omega, size


def test_corner_angular_velocity_matches_cross_product_and_is_readonly():
    args = geometry()
    before = [a.clone() for a in args]
    rng = torch.get_rng_state().clone()
    h, v = corner_vertical_states(*args)
    assert torch.equal(h, args[0][..., None].expand(-1, -1, 4))
    for corner, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        offset = args[2] * sx * 0.055 + args[3] * sy * 0.037
        expected = args[1] + torch.cross(args[4], offset, dim=-1)[..., 2]
        torch.testing.assert_close(v[..., corner], expected)
    assert all(torch.equal(a, b) for a, b in zip(args, before, strict=True))
    assert torch.equal(rng, torch.get_rng_state())


def test_rotated_foot_corner_height_and_velocity_match_finite_difference():
    h, vz, x, y, omega, size = geometry()
    angle = torch.tensor(0.3, dtype=h.dtype)
    x[:] = torch.tensor([angle.cos(), 0, -angle.sin()])
    y[:] = torch.tensor([0, 1.0, 0])
    omega[:] = torch.tensor([0, 3.0, 0])
    corners, velocity = corner_vertical_states(h, vz, x, y, omega, size)
    dt = 1e-6
    next_angle = angle + 3 * dt
    next_x = x.clone()
    next_x[:] = torch.tensor([next_angle.cos(), 0, -next_angle.sin()])
    after, _ = corner_vertical_states(h + vz * dt, vz, next_x, y, omega, size)
    torch.testing.assert_close((after - corners) / dt, velocity, atol=1e-6, rtol=0)
    assert not torch.equal(corners[..., 0], corners[..., 2])


def test_feet_and_corner_permutation_invariance():
    h = torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) * 0.0003
    v = -0.04 - torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) * 0.002
    m = torch.ones(3, dtype=torch.bool)
    a = soft_landing_cost(h, v, m)
    torch.testing.assert_close(a, soft_landing_cost(h.flip(1), v.flip(1), m))
    torch.testing.assert_close(a, soft_landing_cost(h.flip(2), v.flip(2), m))


@pytest.mark.parametrize("index", range(6))
def test_geometry_shape_guard(index):
    args = list(geometry())
    args[index] = args[index][:1]
    with pytest.raises(ValueError):
        corner_vertical_states(*args)


@pytest.mark.parametrize("profile", SOFT_LANDING_PROFILES)
def test_same61_parent_settings_new118_training_seed_fixed_budget(profile):
    seed, setup = training_setup(profile, Path("payload.usd"))
    previous_seed, previous = training_setup("exploration03_small_step", Path("payload.usd"))
    assert previous_seed == 117 and seed == 118 and setup == previous
    assert auxiliary_evaluation_size(profile) == 512
    assert all(profile in group for group in (SUPPORT_YAW_PROFILES, UNCHANGED_SMALL_STEP_PROFILES))
    assert setup.count("agent.actor.distribution_cfg.std_range=[0.03,0.03]") == 1
    assert setup.count("env.rewards.core_clearance.weight=-7.0") == 1


@pytest.mark.parametrize("profile", SOFT_LANDING_PROFILES)
def test_exact_parent_rejected_before_any_io(profile, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "never_runs", "--profile", profile])
    with pytest.raises(SystemExit):
        main()
    assert "exact reviewed round61" in capsys.readouterr().err


@pytest.mark.parametrize("profile", SOFT_LANDING_PROFILES)
@pytest.mark.parametrize("envs,updates", [(256, 600), (512, 599), (512, 601)])
def test_budget_rejected_before_simulation(profile, envs, updates, monkeypatch, capsys):
    monkeypatch.setattr("tools.train_robustness.sha", lambda _: MANIFEST)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--name",
            "never_runs",
            "--profile",
            profile,
            "--checkpoint",
            "unused",
            "--checkpoint-sha256",
            PARENT,
            "--parent-manifest",
            "unused",
            "--num-envs",
            str(envs),
            "--iterations",
            str(updates),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert "reviewed512-environment600-update" in capsys.readouterr().err


@pytest.mark.parametrize("module", ["tools.probe_robustness", "tools.probe_learning_rate"])
def test_native_probe_task_whitelists(module, tmp_path, monkeypatch, capsys):
    import importlib

    p = tmp_path / "existing.json"
    p.touch()
    extra = (
        []
        if module.endswith("probe_robustness")
        else [
            "--source-checkpoint",
            "unused",
            "--source-sha256",
            PARENT,
            "--checkpoint",
            "unused",
            "--checkpoint-sha256",
            PARENT,
        ]
    )
    monkeypatch.setattr(sys, "argv", ["probe", "--task", TASK, "--output", str(p), *extra])
    with pytest.raises(SystemExit):
        importlib.import_module(module).main()
    error = capsys.readouterr().err.lower()
    assert "fresh output" in error and "invalid choice" not in error


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_config_only_one_reward_added_no_other_setting_or_old_task_change():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.mdp.soft_landing_reward import soft_landing

    _, setup = training_setup("soft_landing_matched_control", Path("payload.usd"))
    old, old_agent = resolve_task_config(
        "DoubleFeet-SupportYawMemoryWalk-v7",
        "rsl_rl_cfg_entry_point",
        overrides=["physics=newton_mjwarp", *setup],
    )
    new, agent = resolve_task_config(
        TASK, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *setup]
    )
    old.validate()
    new.validate()
    assert_cfg_equal(old_agent, agent)
    for field in fields(old):
        if field.name != "rewards":
            assert_cfg_equal(getattr(old, field.name), getattr(new, field.name))
    assert set(vars(new.rewards)) == set(vars(old.rewards)) | {"soft_landing"}
    for name, value in vars(old.rewards).items():
        assert_cfg_equal(value, getattr(new.rewards, name))
    assert new.rewards.soft_landing.func is soft_landing
    assert new.rewards.soft_landing.weight == -0.25
    assert set(new.rewards.soft_landing.params) == {"asset_cfg", "offsets", "sizes"}
    for key in new.rewards.soft_landing.params:
        assert_cfg_equal(
            new.rewards.soft_landing.params[key], old.rewards.core_clearance.params[key]
        )
    assert not hasattr(new.rewards, "yaw_change")
    for task in (
        "DoubleFeet-MemoryRobustWalk-v5",
        "DoubleFeet-MemoryRobustLineFollow-v5",
        "DoubleFeet-SupportYawMemoryWalk-v7",
        "DoubleFeet-YawChangeMemoryWalk-v9",
    ):
        cfg, _ = resolve_task_config(
            task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
        )
        assert not hasattr(cfg.rewards, "soft_landing")
