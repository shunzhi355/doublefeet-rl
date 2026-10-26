import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_endpoint_lag_rehearsal import rehearsal_pair
from tools.lag_focus_checks import compare_upper_gyro_probes
from tools.train_robustness import training_setup

from doublefeet_rl.robustness import StepDelay, nominal_cohort, upper_gyro_lag_cohort


def test_complementary96_cohort_is_global_disjoint_and_draws_no_rng():
    nominal = nominal_cohort(512, .25, "cpu")
    rng = torch.get_rng_state().clone()
    mask = upper_gyro_lag_cohort(nominal, True)
    assert mask.sum() == 96
    assert torch.equal(mask.nonzero().flatten(), torch.arange(321, 512, 2))
    assert not (mask & nominal).any()
    assert torch.equal(rng, torch.get_rng_state())
    assert upper_gyro_lag_cohort(None) is None
    for bad in (None, 1, "False"):
        with pytest.raises(ValueError):
            upper_gyro_lag_cohort(nominal, bad)
    for bad in (nominal.float(), nominal.reshape(2, 256), torch.zeros(2, dtype=torch.bool)):
        with pytest.raises(ValueError):
            upper_gyro_lag_cohort(bad, True)


def test_profile_preserves50_all_settings_and_lr_plus_explicit_gyro_focus():
    old = training_setup("endpoint_lag_small_step", Path("payload.usd"))
    seed, settings = training_setup("upper_gyro_small_step", Path("payload.usd"))
    assert old == training_setup("endpoint_lag_small_step", Path("payload.usd"))
    assert seed == 111 and old[0] == 110
    assert settings[:-1] == old[1] and settings[-1] == "env.upper_gyro_lag_focus=True"
    assert "agent.algorithm.learning_rate=0.000015" in settings
    assert "env.rewards.yaw_error.weight=-5.0" in settings


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_training_flag_is_opt_in_and_formal_tasks_keep_all_independent_delays():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    for task in ("DoubleFeet-MemoryRobustWalk-v5", "DoubleFeet-MemoryRobustLineFollow-v5"):
        cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp"])
        cfg.validate()
        assert cfg.upper_gyro_lag_focus is False
        assert cfg.nominal_fraction == 0
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            assert tuple(getattr(cfg.observations.policy, term).params["delay_steps"]) == (0, 1)
    _, settings = training_setup("upper_gyro_small_step", Path("payload.usd"))
    cfg, agent = resolve_task_config("DoubleFeet-AlignedMemoryWalk-v6", "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *settings])
    cfg.validate()
    assert cfg.upper_gyro_lag_focus is True and cfg.endpoint_imu_action_lag_focus is True
    assert cfg.nominal_fraction == .25 and agent.algorithm.learning_rate == 1.5e-5


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
@pytest.mark.parametrize("source", ["action", "gyro", "gravity", "q", "qd"])
@pytest.mark.parametrize("half", [False, True])
def test_native_only_gyro_changes_and_partial_resets_preserve_other_ids_and_history(source, half):
    from doublefeet_rl.tasks.mdp.robustness import _apply_lag_focus

    cfg = SimpleNamespace(nominal_fraction=.25, imu_action_lag_focus=True,
                          imu_action_lag_upper_only=True, endpoint_imu_action_lag_focus=True,
                          upper_gyro_lag_focus=True, upper_gyro_lag_half_focus=half,
                          events=SimpleNamespace(
                              physics_material=SimpleNamespace(params=dict(
                                  stratify_at=.8, endpoint_focus=True,
                                  static_friction_range=(.65, 1.1)))))
    env = SimpleNamespace(num_envs=512, device="cpu", cfg=cfg)
    buffer = StepDelay(512, 1, (0, 1), "cpu")
    buffer.update(torch.arange(512.)[:, None], 12)
    raw, rng = buffer.delay.clone(), torch.get_rng_state().clone()
    _apply_lag_focus(env, buffer, None, source)
    oldmask = env._robust_imu_action_lag_cohort | env._robust_endpoint_lag_cohort
    extra = env._robust_upper_gyro_lag_cohort
    assert extra.sum() == (48 if half else 96) and not (extra & oldmask).any()
    expected = raw.clone()
    if source in ("action", "gyro", "gravity"):
        expected[oldmask] = 1
    if source == "gyro":
        expected[extra] = 1
    assert torch.equal(buffer.delay, expected) and torch.equal(buffer.pre_focus_delay, raw)
    assert torch.equal(rng, torch.get_rng_state())
    saved = {k: getattr(buffer, k).clone() for k in (
        "delay", "history", "ready", "last_step", "pre_focus_delay")}
    ids = torch.tensor([0, 128, 130, 314, 319, 320, 321, 323, 510, 511])
    rest = torch.ones(512, dtype=torch.bool)
    rest[ids] = False
    buffer.reset(ids)
    raw, rng = buffer.delay.clone(), torch.get_rng_state().clone()
    _apply_lag_focus(env, buffer, ids, source)
    expected = raw.clone()
    if source in ("action", "gyro", "gravity"):
        expected[ids[oldmask[ids]]] = 1
    if source == "gyro":
        expected[ids[extra[ids]]] = 1
    assert torch.equal(buffer.delay, expected)
    assert torch.equal(buffer.pre_focus_delay[ids], raw[ids])
    for key, value in saved.items():
        assert torch.equal(getattr(buffer, key)[rest], value[rest])
    assert torch.equal(buffer.history, saved["history"])
    assert not buffer.ready[ids].any() and (buffer.last_step[ids] == -1).all()
    assert torch.equal(rng, torch.get_rng_state())
    cfg.endpoint_imu_action_lag_focus = False
    with pytest.raises(ValueError, match="complete endpoint-lag"):
        _apply_lag_focus(env, buffer, ids, source)


def test_native_comparison_rejects_any_nonselected_domain_delay_rng_change():
    _, off = rehearsal_pair()
    off.update(upper_gyro_lag_focus=False, upper_gyro_lag_cohort=None)
    on = copy.deepcopy(off)
    mask = [i >= 320 and i % 2 == 1 for i in range(512)]
    on.update(upper_gyro_lag_focus=True, upper_gyro_lag_cohort=mask)
    on["delay_steps"]["gyro"] = [1 if mask[i] else v
                                for i, v in enumerate(off["delay_steps"]["gyro"])]
    saved = copy.deepcopy((off, on))
    assert compare_upper_gyro_probes(off, on)["extra_gyro_focus_envs"] == 96
    assert (off, on) == saved
    for key, value in (("upper_gyro_lag_focus", False), ("upper_gyro_lag_cohort", [False] * 512),
                       ("rng_sha256", {}), ("sampled_delta_v", []),
                       ("loaded_base_masses_kg", [1.4] * 512), ("contact_world_ids", [0]),
                       ("contact_friction", [[float("nan"), 1.]] * 512)):
        bad = copy.deepcopy(on)
        bad[key] = value
        with pytest.raises(ValueError):
            compare_upper_gyro_probes(off, bad)
    for channel, index in (("gyro", 128), ("gyro", 319), ("gyro", 321),
                           ("action", 321), ("gravity", 323), ("q", 511), ("qd", 321)):
        bad = copy.deepcopy(on)
        bad["delay_steps"][channel][index] ^= 1
        with pytest.raises(ValueError, match="nonselected"):
            compare_upper_gyro_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["pre_focus_delay_steps"]["gyro"][321] ^= 1
    with pytest.raises(ValueError, match="original draws"):
        compare_upper_gyro_probes(off, bad)
