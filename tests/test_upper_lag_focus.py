import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from test_mu_endpoint import probe_pair as endpoint_pair
from tools.lag_focus_checks import compare_upper_lag_probes

from doublefeet_rl.robustness import (
    StepDelay,
    focused_delay_samples,
    friction_endpoint_samples,
    imu_action_lag_cohort,
    nominal_cohort,
    stratify_friction,
)


def test_upper96_mask_is_disjoint_from_all_lower_and_endpoint_ids_without_rng():
    nominal = nominal_cohort(512, .25, "cpu")
    ids = torch.arange(512)
    original = torch.zeros(512, dtype=torch.long)
    before = torch.get_rng_state().clone()
    mu, lower = stratify_friction(torch.full((512,), .7), ids, nominal, (.65, 1.1), .8)
    _, endpoint = friction_endpoint_samples(mu, ids, nominal, lower, (.65, 1.1), True)
    focus = imu_action_lag_cohort(nominal, True, True)
    assert torch.equal(focus.nonzero().flatten(), torch.arange(320, 512, 2))
    assert focus.sum() == 96 and not (focus & (lower | nominal | endpoint)).any()
    for source in ("action", "gyro", "gravity", "q", "qd"):
        actual = focused_delay_samples(original, ids, focus, (0, 1), source)
        assert torch.equal(actual[~focus], original[~focus])
        assert torch.all(actual[focus] == (0 if source in ("q", "qd") else 1))
    assert torch.equal(before, torch.get_rng_state())
    assert imu_action_lag_cohort(nominal, True).sum() == 192  # Legacy46 is unchanged.
    assert imu_action_lag_cohort(nominal, False, False) is None
    for enabled, upper in ((False, True), (True, 1), (True, None)):
        with pytest.raises(ValueError):
            imu_action_lag_cohort(nominal, enabled, upper)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
@pytest.mark.parametrize("source", ["action", "gyro", "gravity", "q", "qd"])
def test_native_upper_only_partial_reset_preserves_lower_draws_and_unreset_state(source):
    from doublefeet_rl.tasks.mdp.robustness import _apply_lag_focus

    params = dict(stratify_at=.8, endpoint_focus=True, static_friction_range=(.65, 1.1))
    env = SimpleNamespace(num_envs=512, device="cpu", cfg=SimpleNamespace(
        nominal_fraction=.25, imu_action_lag_focus=True, imu_action_lag_upper_only=True,
        events=SimpleNamespace(physics_material=SimpleNamespace(params=params))))
    b = StepDelay(512, 1, (0, 1), "cpu")
    b.update(torch.arange(512.)[:, None], 12)
    raw = b.delay.clone()
    state = torch.get_rng_state().clone()
    _apply_lag_focus(env, b, None, source)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(b.delay[:320], raw[:320])
    assert torch.equal(b.pre_focus_delay, raw)
    before = {k: getattr(b, k).clone() for k in (
        "delay", "history", "ready", "last_step", "pre_focus_delay")}
    ids = torch.tensor([0, 128, 130, 319, 320, 321, 510, 511])
    rest = torch.ones(512, dtype=torch.bool)
    rest[ids] = False
    b.reset(ids)
    raw, state = b.delay.clone(), torch.get_rng_state().clone()
    _apply_lag_focus(env, b, ids, source)
    expected = raw.clone()
    if source not in ("q", "qd"):
        expected[ids[env._robust_imu_action_lag_cohort[ids]]] = 1
    assert torch.equal(b.delay, expected) and torch.equal(b.pre_focus_delay[ids], raw[ids])
    assert torch.equal(state, torch.get_rng_state())
    for k, value in before.items():
        assert torch.equal(getattr(b, k)[rest], value[rest])
    assert torch.equal(b.history, before["history"])
    assert not b.ready[ids].any() and (b.last_step[ids] == -1).all()
    if source in ("q", "qd"):
        assert torch.equal(b.delay, raw)
    for key, bad in (("stratify_at", None), ("endpoint_focus", False),
                     ("static_friction_range", (.65, .8))):
        old = params[key]
        params[key] = bad
        with pytest.raises(ValueError, match="endpoint bands"):
            _apply_lag_focus(env, b, ids, source)
        params[key] = old
    env.cfg.imu_action_lag_focus = False
    with pytest.raises(ValueError, match="requires enabled"):
        _apply_lag_focus(env, b, ids, source)


def upper_pair():
    _, off = endpoint_pair()
    off.update(imu_action_lag_upper_only=False)
    raw = {k: [(i + j) % 2 for i in range(512)]
           for j, k in enumerate(("action", "gyro", "gravity", "q", "qd"))}
    off["delay_steps"] = {k: [0] * 128 + v[128:] for k, v in raw.items()}
    on = copy.deepcopy(off)
    mask = [i >= 320 and i % 2 == 0 for i in range(512)]
    on.update(imu_action_lag_focus=True, imu_action_lag_upper_only=True,
              imu_action_lag_focus_cohort=mask, pre_focus_delay_steps=raw)
    for channel in ("action", "gyro", "gravity"):
        on["delay_steps"][channel] = [1 if mask[i] else v
                                     for i, v in enumerate(off["delay_steps"][channel])]
    return off, on


def test_upper_native_comparison_checks_endpoint_preservation_and_all_delay_channels():
    off, on = upper_pair()
    result = compare_upper_lag_probes(off, on)
    assert result["focus_envs"] == 96 and result["lower_and_endpoint_delay_samples_preserved"]
    for key, value in (("imu_action_lag_upper_only", False), ("mu_endpoint_focus", False),
                       ("endpoint_mu_cohort", [False] * 512),
                       ("contact_friction", [[1., 1.]] * 512),
                       ("sampled_delta_v", [[.1] * 6] * 512),
                       ("imu_action_lag_focus_cohort", [i >= 128 and i % 2 == 0
                                                        for i in range(512)])):
        bad = copy.deepcopy(on)
        bad[key] = value
        with pytest.raises(ValueError):
            compare_upper_lag_probes(off, bad)
    for channel, index in (("action", 128), ("gyro", 130), ("gravity", 319),
                           ("q", 320), ("qd", 510)):
        bad = copy.deepcopy(on)
        bad["delay_steps"][channel][index] ^= 1
        with pytest.raises(ValueError, match="nonselected"):
            compare_upper_lag_probes(off, bad)
