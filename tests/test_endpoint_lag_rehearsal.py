import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from test_upper_lag_focus import upper_pair
from tools.lag_focus_checks import compare_endpoint_lag_probes

from doublefeet_rl.robustness import (
    StepDelay,
    endpoint_lag_cohort,
    focused_delay_samples,
    imu_action_lag_cohort,
    nominal_cohort,
)


def test_endpoint32_is_separate_from_upper96_and_preserves_rng_and_feedback():
    nominal = nominal_cohort(512, .25, "cpu")
    before = torch.get_rng_state().clone()
    extra = endpoint_lag_cohort(nominal, True)
    upper = imu_action_lag_cohort(nominal, True, True)
    assert torch.equal(extra.nonzero().flatten(), torch.arange(128, 320, 6))
    assert extra.sum() == 32 and upper.sum() == 96 and (extra | upper).sum() == 128
    assert not (extra & (upper | nominal)).any()
    ids = torch.tensor([128, 130, 134, 314, 318, 320, 321, 511, 0])
    raw = torch.zeros(len(ids), dtype=torch.long)
    for source in ("action", "gyro", "gravity", "q", "qd"):
        actual = focused_delay_samples(raw, ids, upper | extra, (0, 1), source)
        expected = torch.zeros_like(raw) if source in ("q", "qd") else (upper | extra)[ids].long()
        assert torch.equal(actual, expected)
    assert torch.equal(before, torch.get_rng_state())
    assert endpoint_lag_cohort(None) is None
    for flag in (1, None, "False"):
        with pytest.raises(ValueError):
            endpoint_lag_cohort(nominal, flag)
    for bad in (nominal.float(), nominal.reshape(2, 256), torch.zeros(4, dtype=torch.bool)):
        with pytest.raises(ValueError):
            endpoint_lag_cohort(bad, True)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
@pytest.mark.parametrize("source", ["action", "gyro", "gravity", "q", "qd"])
def test_native_endpoint_rehearsal_partial_reset_preserves_other_channels_and_ids(source):
    from doublefeet_rl.tasks.mdp.robustness import _apply_lag_focus

    params = dict(stratify_at=.8, endpoint_focus=True, static_friction_range=(.65, 1.1))
    env = SimpleNamespace(num_envs=512, device="cpu", cfg=SimpleNamespace(
        nominal_fraction=.25, imu_action_lag_focus=True, imu_action_lag_upper_only=True,
        endpoint_imu_action_lag_focus=True,
        events=SimpleNamespace(physics_material=SimpleNamespace(params=params))))
    buffer = StepDelay(512, 1, (0, 1), "cpu")
    buffer.update(torch.arange(512.)[:, None], 12)
    raw, rng = buffer.delay.clone(), torch.get_rng_state().clone()
    _apply_lag_focus(env, buffer, None, source)
    mask = env._robust_imu_action_lag_cohort | env._robust_endpoint_lag_cohort
    expected = raw.clone()
    if source not in ("q", "qd"):
        expected[mask] = 1
    assert torch.equal(buffer.delay, expected) and torch.equal(buffer.pre_focus_delay, raw)
    assert torch.equal(rng, torch.get_rng_state())
    assert env._robust_imu_action_lag_cohort.sum() == 96
    assert env._robust_endpoint_lag_cohort.sum() == 32
    before = {k: getattr(buffer, k).clone() for k in (
        "delay", "history", "ready", "last_step", "pre_focus_delay")}
    ids = torch.tensor([0, 128, 130, 134, 314, 318, 319, 320, 321, 510])
    rest = torch.ones(512, dtype=torch.bool)
    rest[ids] = False
    buffer.reset(ids)
    raw, rng = buffer.delay.clone(), torch.get_rng_state().clone()
    _apply_lag_focus(env, buffer, ids, source)
    expected = raw.clone()
    if source not in ("q", "qd"):
        expected[ids[mask[ids]]] = 1
    assert torch.equal(buffer.delay, expected)
    assert torch.equal(buffer.pre_focus_delay[ids], raw[ids])
    for key, value in before.items():
        assert torch.equal(getattr(buffer, key)[rest], value[rest])
    assert torch.equal(buffer.history, before["history"])
    assert not buffer.ready[ids].any() and (buffer.last_step[ids] == -1).all()
    assert torch.equal(rng, torch.get_rng_state())
    env.cfg.imu_action_lag_upper_only = False
    with pytest.raises(ValueError, match="requires the reviewed"):
        _apply_lag_focus(env, buffer, ids, source)
    env.cfg.imu_action_lag_upper_only = True
    params["endpoint_focus"] = False
    with pytest.raises(ValueError, match="endpoint bands"):
        _apply_lag_focus(env, buffer, ids, source)


def rehearsal_pair():
    _, off = upper_pair()
    off.update(endpoint_imu_action_lag_focus=False, endpoint_lag_cohort=None,
               action_delay_steps=off["delay_steps"]["action"].copy())
    on = copy.deepcopy(off)
    mask = [i in range(128, 320, 6) for i in range(512)]
    on.update(endpoint_imu_action_lag_focus=True, endpoint_lag_cohort=mask)
    for channel in ("action", "gyro", "gravity"):
        on["delay_steps"][channel] = [1 if mask[i] else value
                                     for i, value in enumerate(off["delay_steps"][channel])]
    on["action_delay_steps"] = on["delay_steps"]["action"].copy()
    return off, on


def test_native_endpoint_comparison_checks_all_draws_masks_domains_contacts_and_feedback():
    off, on = rehearsal_pair()
    result = compare_endpoint_lag_probes(off, on)
    assert result["endpoint_focus_envs"] == 32 and result["upper_focus_envs"] == 96
    assert result["combined_focus_envs"] == 128 and result["q_qd_samples_preserved"]
    for key, value in (("endpoint_imu_action_lag_focus", False), ("mu_endpoint_focus", False),
                       ("endpoint_lag_cohort", on["endpoint_mu_cohort"]),
                       ("rng_sha256", {}), ("contact_friction", [[float("nan"), 1.]] * 512),
                       ("loaded_base_masses_kg", [1.4] * 512),
                       ("contact_world_ids", list(range(511)))):
        bad = copy.deepcopy(on)
        bad[key] = value
        with pytest.raises(ValueError):
            compare_endpoint_lag_probes(off, bad)
    for channel, index in (("action", 130), ("gyro", 319), ("gravity", 321),
                           ("q", 128), ("qd", 314)):
        bad = copy.deepcopy(on)
        bad["delay_steps"][channel][index] ^= 1
        with pytest.raises(ValueError, match="nonselected"):
            compare_endpoint_lag_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["pre_focus_delay_steps"]["q"][128] ^= 1
    with pytest.raises(ValueError, match="original draws"):
        compare_endpoint_lag_probes(off, bad)
