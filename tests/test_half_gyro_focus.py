import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from test_endpoint_lag_rehearsal import rehearsal_pair
from tools.lag_focus_checks import compare_upper_gyro_probes
from tools.train_robustness import training_setup

from doublefeet_rl.robustness import nominal_cohort, upper_gyro_lag_cohort


def test_half_focus_releases_exact48_original_draws_without_rng():
    nominal = nominal_cohort(512, .25, "cpu")
    rng = torch.get_rng_state().clone()
    full = upper_gyro_lag_cohort(nominal, True)
    half = upper_gyro_lag_cohort(nominal, True, half=True)
    assert torch.equal(half.nonzero().flatten(), torch.arange(321, 512, 4))
    assert torch.equal((full & ~half).nonzero().flatten(), torch.arange(323, 512, 4))
    assert half.sum() == 48 and full.sum() == 96 and not (half & ~full).any()
    assert torch.equal(rng, torch.get_rng_state())
    for bad in (None, 1, "False"):
        with pytest.raises(ValueError):
            upper_gyro_lag_cohort(nominal, True, half=bad)
    with pytest.raises(ValueError, match="requires enabled"):
        upper_gyro_lag_cohort(nominal, False, half=True)
    with pytest.raises(ValueError, match="divisible by four"):
        upper_gyro_lag_cohort(torch.zeros(4, dtype=torch.bool), True, half=True)


def test_half_profile_changes_only_training_subset_and_seed_from51():
    usd = Path("payload.usd")
    seed, settings = training_setup("half_gyro_small_step", usd)
    old_seed, old = training_setup("upper_gyro_small_step", usd)
    assert seed == 112 and old_seed == 111
    assert settings == [*old, "env.upper_gyro_lag_half_focus=True"]
    assert "agent.algorithm.learning_rate=0.000015" in settings
    assert not any("init_state" in s or "neutral" in s for s in settings)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_half_is_training_only_and_all_formal_delays_remain_independent():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-MemoryRobustLineFollow-v5"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
        cfg.validate()
        assert cfg.upper_gyro_lag_focus is False and cfg.upper_gyro_lag_half_focus is False
        assert cfg.nominal_fraction == 0
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            assert tuple(getattr(cfg.observations.policy, term).params["delay_steps"]) == (0, 1)
    _, settings = training_setup("half_gyro_small_step", Path("payload.usd"))
    cfg, agent = resolve_task_config("DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *settings])
    cfg.validate()
    assert cfg.upper_gyro_lag_focus is True and cfg.upper_gyro_lag_half_focus is True
    assert cfg.endpoint_imu_action_lag_focus is True and cfg.nominal_fraction == .25
    assert agent.algorithm.learning_rate == 1.5e-5


def test_half_native_comparison_rejects_wrong_mask_mode_original_draws_or_other_channels():
    _, off = rehearsal_pair()
    off.update(upper_gyro_lag_focus=False, upper_gyro_lag_half_focus=False,
               upper_gyro_lag_cohort=None)
    on = copy.deepcopy(off)
    mask = [i >= 320 and i % 4 == 1 for i in range(512)]
    on.update(upper_gyro_lag_focus=True, upper_gyro_lag_half_focus=True,
              upper_gyro_lag_cohort=mask)
    on["delay_steps"]["gyro"] = [1 if mask[i] else v
                                for i, v in enumerate(off["delay_steps"]["gyro"])]
    saved = copy.deepcopy((off, on))
    assert compare_upper_gyro_probes(off, on)["extra_gyro_focus_envs"] == 48
    assert (off, on) == saved
    bad = copy.deepcopy(on)
    bad["upper_gyro_lag_cohort"] = [int(v) for v in mask]
    with pytest.raises(ValueError, match="cohort evidence"):
        compare_upper_gyro_probes(off, bad)
    for value in (False, None, 1, "True"):
        bad = copy.deepcopy(on)
        bad["upper_gyro_lag_half_focus"] = value
        with pytest.raises(ValueError):
            compare_upper_gyro_probes(off, bad)
    for channel, index in (("gyro", 323), ("gyro", 511), ("gyro", 321),
                           ("action", 321), ("gravity", 325), ("q", 509), ("qd", 321)):
        bad = copy.deepcopy(on)
        bad["delay_steps"][channel][index] ^= 1
        with pytest.raises(ValueError, match="nonselected"):
            compare_upper_gyro_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["pre_focus_delay_steps"]["gyro"][323] ^= 1
    with pytest.raises(ValueError, match="original draws"):
        compare_upper_gyro_probes(off, bad)
