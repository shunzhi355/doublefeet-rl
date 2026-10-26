import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from test_endpoint_lag_rehearsal import rehearsal_pair
from tools.lag_focus_checks import compare_half_gyro_replay, compare_upper_gyro_probes
from tools.train_robustness import auxiliary_evaluation_size, training_setup

from doublefeet_rl.robustness import nominal_cohort, upper_gyro_lag_cohort


def test_three_quarter_nested72_ids_preserve_rng_and_old_masks():
    nominal = nominal_cohort(512, .25, "cpu")
    rng = torch.get_rng_state().clone()
    full = upper_gyro_lag_cohort(nominal, True)
    half = upper_gyro_lag_cohort(nominal, True, half=True)
    new = upper_gyro_lag_cohort(nominal, True, three_quarter=True)
    expected = torch.tensor([i >= 320 and i % 2 == 1 and i % 8 != 7 for i in range(512)])
    assert torch.equal(new, expected) and new.sum() == 72
    assert torch.equal((new & ~half).nonzero().flatten(), torch.arange(323, 512, 8))
    assert torch.equal((full & ~new).nonzero().flatten(), torch.arange(327, 512, 8))
    assert not (half & ~new).any() and not (new & ~full).any()
    assert torch.equal(half.nonzero().flatten(), torch.arange(321, 512, 4))
    assert torch.equal(full.nonzero().flatten(), torch.arange(321, 512, 2))
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("bad", [None, 1, "True"])
def test_three_quarter_requires_explicit_boolean(bad):
    with pytest.raises(ValueError):
        upper_gyro_lag_cohort(nominal_cohort(512, .25, "cpu"), True, three_quarter=bad)


def test_three_quarter_rejects_mutually_inconsistent_or_unsupported_cohorts():
    nominal = nominal_cohort(512, .25, "cpu")
    with pytest.raises(ValueError, match="exclusive"):
        upper_gyro_lag_cohort(nominal, True, half=True, three_quarter=True)
    with pytest.raises(ValueError, match="requires enabled"):
        upper_gyro_lag_cohort(nominal, False, three_quarter=True)
    with pytest.raises(ValueError, match="divisible by eight"):
        upper_gyro_lag_cohort(nominal_cohort(16, .25, "cpu"), True, three_quarter=True)


def test_three_quarter_profile_preserves52seed_and_all_other_settings():
    usd = Path("payload.usd")
    seed, new = training_setup("three_quarter_gyro_small_step", usd)
    old_seed, old = training_setup("half_gyro_small_step", usd)
    assert seed == old_seed == 112
    assert new == [s.replace("env.upper_gyro_lag_half_focus=True",
                            "env.upper_gyro_lag_three_quarter_focus=True") for s in old]
    assert auxiliary_evaluation_size("three_quarter_gyro_small_step") == 512
    assert "agent.algorithm.learning_rate=0.000015" in new
    assert "env.rewards.yaw_error.weight=-5.0" in new
    assert not any("init_state" in s or "neutral" in s for s in new)


def three_quarter_pair():
    _, off = rehearsal_pair()
    off.update(upper_gyro_lag_focus=False, upper_gyro_lag_half_focus=False,
               upper_gyro_lag_three_quarter_focus=False, upper_gyro_lag_cohort=None)
    on = copy.deepcopy(off)
    mask = [i >= 320 and i % 2 == 1 and i % 8 != 7 for i in range(512)]
    on.update(upper_gyro_lag_focus=True, upper_gyro_lag_three_quarter_focus=True,
              upper_gyro_lag_cohort=mask)
    on["delay_steps"]["gyro"] = [1 if mask[i] else v
                                for i, v in enumerate(off["delay_steps"]["gyro"])]
    return off, on


def test_three_quarter_probe_validates_every_channel_and_original_draw():
    off, on = three_quarter_pair()
    saved = copy.deepcopy((off, on))
    assert compare_upper_gyro_probes(off, on)["extra_gyro_focus_envs"] == 72
    assert (off, on) == saved
    for channel, index in (("gyro", 323), ("gyro", 327), ("gyro", 511),
                           ("action", 323), ("gravity", 323), ("q", 323), ("qd", 323)):
        bad = copy.deepcopy(on)
        bad["delay_steps"][channel][index] ^= 1
        with pytest.raises(ValueError, match="nonselected"):
            compare_upper_gyro_probes(off, bad)
    for value in (False, None, 1, "True"):
        bad = copy.deepcopy(on)
        bad["upper_gyro_lag_three_quarter_focus"] = value
        with pytest.raises(ValueError):
            compare_upper_gyro_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["upper_gyro_lag_half_focus"] = True
    with pytest.raises(ValueError, match="exclusive"):
        compare_upper_gyro_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["pre_focus_delay_steps"]["gyro"][327] ^= 1
    with pytest.raises(ValueError, match="original draws"):
        compare_upper_gyro_probes(off, bad)


def test_three_quarter_rejects_unspecified_parent_before_any_filesystem_work(monkeypatch):
    from tools.train_robustness import main

    monkeypatch.setattr(sys, "argv", ["train_robustness", "--name", "never_runs",
                                    "--profile", "three_quarter_gyro_small_step"])
    with pytest.raises(SystemExit):
        main()


def test_historical_half_replay_allows_only_new_disabled_flag_not_changed_evidence():
    previous, _ = three_quarter_pair()
    previous.update(upper_gyro_lag_half_focus=True, contact_count=512,
                    contact_geom_ids=[[0, 5] for _ in range(512)])
    previous["contact_friction"] = [[v, v, .005, .0001, .0001]
                                    for v in previous["sampled_mu"]]
    previous.pop("upper_gyro_lag_three_quarter_focus")
    replay = previous | {"upper_gyro_lag_three_quarter_focus": False}
    assert compare_half_gyro_replay(previous, replay)["all_historical_nonvolatile_fields_equal"]
    for key, value in (("num_envs", 16), ("sampled_mu", [.65, 1.0]),
                       ("upper_gyro_lag_three_quarter_focus", True), ("unexpected", 1)):
        with pytest.raises(ValueError):
            compare_half_gyro_replay(previous, replay | {key: value})


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_three_quarter_is_opt_in_and_formal_tasks_are_unchanged():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-MemoryRobustLineFollow-v5"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
        cfg.validate()
        assert cfg.upper_gyro_lag_three_quarter_focus is False
        assert cfg.upper_gyro_lag_half_focus is False and cfg.upper_gyro_lag_focus is False
        assert cfg.nominal_fraction == 0
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            assert tuple(getattr(cfg.observations.policy, term).params["delay_steps"]) == (0, 1)
    _, settings = training_setup("three_quarter_gyro_small_step", Path("payload.usd"))
    cfg, agent = resolve_task_config("DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *settings])
    cfg.validate()
    assert cfg.upper_gyro_lag_three_quarter_focus is True
    assert cfg.upper_gyro_lag_focus is True and cfg.upper_gyro_lag_half_focus is False
    assert cfg.endpoint_imu_action_lag_focus is True and cfg.nominal_fraction == .25
    assert agent.algorithm.learning_rate == 1.5e-5
