import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from tools.lag_focus_checks import compare_lag_focus_probes, compare_strict_control

from doublefeet_rl.robustness import (
    StepDelay,
    focused_delay_samples,
    imu_action_lag_cohort,
    nominal_cohort,
    stratify_friction,
)


def test_focus_default_identity_and_interleaved_material_crossing_without_rng():
    nominal = nominal_cohort(512, .25, "cpu")
    samples = torch.randint(0, 2, (512,))
    rng = torch.get_rng_state().clone()
    assert imu_action_lag_cohort(nominal) is None
    assert focused_delay_samples(samples, torch.arange(512), None, (0, 1), "action") is samples
    focus = imu_action_lag_cohort(nominal, True)
    assert focus.sum() == 192 and not (focus & nominal).any()
    assert focus.nonzero().flatten().tolist() == list(range(128, 512, 2))
    _, lower = stratify_friction(torch.full((512,), .7), torch.arange(512), nominal, (.65, 1.1), .8)
    assert (focus & lower).sum() == 96 and (focus & ~lower & ~nominal).sum() == 96
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("source", ["action", "gyro", "gravity", "q", "qd"])
def test_focus_maps_global_partial_ids_and_preserves_other_draws(source):
    nominal = nominal_cohort(8, .25, "cpu")
    focus = imu_action_lag_cohort(nominal, True)
    full = torch.tensor([1, 1, 0, 1, 0, 0, 0, 1])
    ids = torch.tensor([7, 2, 0, 6, 3])
    samples = full[ids]
    original = samples.clone()
    rng = torch.get_rng_state().clone()
    result = focused_delay_samples(samples, ids, focus, (0, 1), source)
    expected = original.clone()
    if source in ("action", "gyro", "gravity"):
        expected[focus[ids]] = 1
    else:
        assert result is samples
    assert torch.equal(result, expected) and torch.equal(samples, original)
    assert torch.equal(rng, torch.get_rng_state())
    assert result[ids == 0] == 1  # Nominal zeroing is the caller's unchanged operation.


def test_focus_rejects_nonboolean_or_missing_cohort_and_unsupported_bounds():
    nominal = nominal_cohort(8, .25, "cpu")
    for bad in (None, 0, 1, .5, "true"):
        with pytest.raises(ValueError):
            imu_action_lag_cohort(nominal, bad)
    for bad in (nominal.long(), nominal[:, None], torch.ones_like(nominal)):
        with pytest.raises(ValueError):
            imu_action_lag_cohort(bad, True)
    focus = imu_action_lag_cohort(nominal, True)
    samples, ids = torch.zeros(8, dtype=torch.long), torch.arange(8)
    for bounds in ((0, 0), (1, 1), (0, 2), (False, 1), (0., 1), ()):
        with pytest.raises(ValueError):
            focused_delay_samples(samples, ids, focus, bounds, "action")
    for raw, indices, mask, channel in (
        (samples, ids, focus, "unknown"), (samples.float(), ids, focus, "q"),
        (samples - 1, ids, focus, "action"), (samples + 2, ids, focus, "action"),
        (samples, ids - 1, focus, "action"), (samples, ids + 1, focus, "action"),
        (samples, ids.float(), focus, "action"), (samples, ids, focus.long(), "action"),
    ):
        with pytest.raises(ValueError):
            focused_delay_samples(raw, indices, mask, (0, 1), channel)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_native_focus_adapter_preserves_partial_reset_state_and_q_feedback():
    from doublefeet_rl.tasks.mdp.robustness import _apply_lag_focus

    env = SimpleNamespace(cfg=SimpleNamespace(imu_action_lag_focus=True, nominal_fraction=.25),
                          num_envs=8, device="cpu")
    ids = torch.tensor([0, 2, 5, 6])
    other = torch.tensor([1, 3, 4, 7])
    for source in ("action", "gyro", "gravity", "q", "qd"):
        b = StepDelay(8, 1, (0, 1), "cpu")
        b.update(torch.arange(8.)[:, None], 12)
        _apply_lag_focus(env, b, None, source)
        before = {k: getattr(b, k).clone() for k in (
            "delay", "history", "ready", "last_step", "pre_focus_delay")}
        b.reset(ids)
        raw = b.delay.clone()
        rng = torch.get_rng_state().clone()
        _apply_lag_focus(env, b, ids, source)
        assert torch.equal(rng, torch.get_rng_state())
        for k, value in before.items():
            assert torch.equal(getattr(b, k)[other], value[other])
        assert torch.equal(b.pre_focus_delay[ids], raw[ids])
        if source in ("q", "qd"):
            assert torch.equal(b.delay, raw)
        else:
            expected = raw.clone()
            expected[ids[env._robust_imu_action_lag_cohort[ids]]] = 1
            assert torch.equal(b.delay, expected)
        assert not b.ready[ids].any() and (b.last_step[ids] == -1).all()
        assert torch.equal(b.history, before["history"])
    env.cfg.imu_action_lag_focus = False
    b = StepDelay(8, 1, (0, 1), "cpu")
    before = b.delay.clone()
    _apply_lag_focus(env, b, None, "action")
    assert torch.equal(b.delay, before) and not hasattr(b, "pre_focus_delay")


def probe_pair():
    nominal = [True, True, False, False, False, False, False, False]
    focus = [False, False, True, False, True, False, True, False]
    off = dict(task="test", num_envs=8, mu_range=[.65, 1.1], mu_split=.8,
               sampled_mu=[1, 1, .7, .7, .7, .9, .9, .9], lower_mu_cohort=[False] * 8,
               nominal_fraction=.25, nominal_cohort=nominal,
               loaded_base_masses_kg=[1.3] * 8, solver_body_masses_kg=[[1.3]] * 8,
               actuator_parameters={"kp": [8.] * 8}, actor_shape=[8, 270], critic_shape=[8, 47],
               rng_sha256={"cpu": "0" * 64, "cuda": "1" * 64},
               accepted_preflight=True, contact_mu_pass=True, solver_mass_pass=True,
               impulse_pass=True, imu_action_lag_focus=False, imu_action_lag_focus_cohort=None)
    raw = {k: [1, 1, 0, 1, 0, 1, 0, 1] for k in ("action", "gyro", "gravity", "q", "qd")}
    off["delay_steps"] = {k: [0, 0, *v[2:]] for k, v in raw.items()}
    on = copy.deepcopy(off)
    on.update(imu_action_lag_focus=True, imu_action_lag_focus_cohort=focus,
              pre_focus_delay_steps=raw)
    for channel in ("action", "gyro", "gravity"):
        on["delay_steps"][channel] = [
            1 if f else v for f, v in zip(focus, off["delay_steps"][channel], strict=True)]
    return off, on


def test_native_pair_comparison_rejects_changed_rng_domain_or_joint_feedback():
    off, on = probe_pair()
    checked = compare_lag_focus_probes(off, on)
    assert checked["accepted_preflight"] and checked["focus_envs"] == 3
    bad = copy.deepcopy(on)
    bad["rng_sha256"]["cuda"] = "2" * 64
    with pytest.raises(ValueError, match="random stream"):
        compare_lag_focus_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["sampled_mu"][2] = .75
    with pytest.raises(ValueError, match="domain"):
        compare_lag_focus_probes(off, bad)
    bad = copy.deepcopy(on)
    bad["delay_steps"]["qd"][2] = 1
    with pytest.raises(ValueError, match="nonselected"):
        compare_lag_focus_probes(off, bad)
    off["rng_sha256"] = on["rng_sha256"] = None
    with pytest.raises(ValueError, match="evidence"):
        compare_lag_focus_probes(off, on)


def test_strict_control_checks_failed_ids_and_actual_domain_not_only_pass_count():
    case = dict(task="DoubleFeet-MemoryRobustWalk-v5", num_envs=2, seconds=30)
    r = dict(initial_domain={"mu": [.7, .9]}, first_episode_seconds=[30, 30],
             first_episode_failures=[[], []], per_environment=[
                 dict(index=0, stage_failures=[]),
                 dict(index=1, stage_failures=["yaw_rate_rmse_rad_s"])])
    compare_strict_control(case, copy.deepcopy(r), r)
    bad = copy.deepcopy(r)
    bad["per_environment"][0]["stage_failures"], bad["per_environment"][1]["stage_failures"] = (
        bad["per_environment"][1]["stage_failures"], [])
    with pytest.raises(ValueError, match="signature"):
        compare_strict_control(case, bad, r)
    bad = copy.deepcopy(r)
    bad["initial_domain"]["mu"][0] = .8
    with pytest.raises(ValueError, match="initial domain"):
        compare_strict_control(case, bad, r)
    bad = copy.deepcopy(r)
    del bad["initial_domain"]
    with pytest.raises(ValueError, match="initial domain"):
        compare_strict_control(case, bad, r)
