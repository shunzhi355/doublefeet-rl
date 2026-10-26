import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from tools.endpoint_checks import compare_endpoint_probes

from doublefeet_rl.robustness import friction_endpoint_samples, nominal_cohort, stratify_friction


def fixture():
    torch.manual_seed(107)
    nominal = nominal_cohort(512, .25, "cpu")
    ids = torch.arange(512)
    mapped, lower = stratify_friction(torch.empty(512).uniform_(.65, 1.1), ids,
                                      nominal, (.65, 1.1), .8)
    return mapped, ids, nominal, lower


def test_default_endpoint_identity_no_rng_and_no_optional_mask_required():
    samples, ids, nominal, _ = fixture()
    state = torch.get_rng_state().clone()
    result, endpoint = friction_endpoint_samples(samples, ids, nominal, None, (.65, 1.1))
    assert result is samples and endpoint is None
    assert torch.equal(state, torch.get_rng_state())


def test_endpoint96_global_ids_unchanged_other_samples_and_partial_mapping_no_rng():
    samples, ids, nominal, lower = fixture()
    original, state = samples.clone(), torch.get_rng_state().clone()
    result, endpoint = friction_endpoint_samples(samples, ids, nominal, lower, (.65, 1.1), True)
    assert torch.equal(endpoint.nonzero().flatten(), torch.arange(128, 320, 2))
    assert endpoint.sum() == 96 and not (endpoint & nominal).any()
    assert torch.all(result[endpoint] == .65)
    assert torch.equal(result[~endpoint], original[~endpoint])
    partial_ids = torch.tensor([510, 128, 319, 0, 130, 511, 127])
    partial, mask = friction_endpoint_samples(samples[partial_ids], partial_ids,
                                              nominal, lower, (.65, 1.1), True)
    assert torch.equal(partial, result[partial_ids]) and torch.equal(mask, endpoint)
    assert torch.equal(state, torch.get_rng_state()) and torch.equal(samples, original)


def test_endpoint_invalid_inputs_fail_closed():
    samples, ids, nominal, lower = fixture()
    for flag in (1, None, "False"):
        with pytest.raises(ValueError):
            friction_endpoint_samples(samples, ids, nominal, lower, (.65, 1.1), flag)
    for bad in (None, nominal, lower.roll(1), lower.float()):
        with pytest.raises(ValueError):
            friction_endpoint_samples(samples, ids, nominal, bad, (.65, 1.1), True)
    for bounds in ((.65,), (.65, float("nan")), (True, 1.1), (1.1, .65)):
        with pytest.raises(ValueError):
            friction_endpoint_samples(samples, ids, nominal, lower, bounds, True)
    for a, b in ((samples * float("nan"), ids), (samples * 2, ids),
                 (samples, ids + 1), (samples, ids.float())):
        with pytest.raises(ValueError):
            friction_endpoint_samples(a, b, nominal, lower, (.65, 1.1), True)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_native_material_adapter_default_rng_and_partial_updates():
    from doublefeet_rl.tasks.mdp.robustness import RandomizeContactMaterial

    env = SimpleNamespace(num_envs=512, device="cpu",
                          cfg=SimpleNamespace(nominal_fraction=.25))

    def adapter():
        term = object.__new__(RandomizeContactMaterial)
        term.manager = SimpleNamespace(add_model_change=lambda flags: None)
        term.flags = 1
        term.robots = torch.arange(1024).reshape(512, 2)
        term.floors = torch.tensor([1024])
        term.mu = torch.zeros(1025)
        term.restitution = torch.zeros(1025)
        term.sampled_mu = torch.zeros(512)
        term.lower_mu_cohort = term.endpoint_mu_cohort = term.pre_endpoint_mu = None
        return term

    off, on = adapter(), adapter()
    kwargs = dict(static_friction_range=(.65, 1.1), dynamic_friction_range=(.65, 1.1),
                  restitution_range=(0., 0.), num_buckets=1, asset_cfg=None, stratify_at=.8)
    torch.manual_seed(107)
    off(env, None, **kwargs)
    state = torch.get_rng_state().clone()
    torch.manual_seed(107)
    on(env, None, **kwargs, endpoint_focus=True)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(off.sampled_mu, on.pre_endpoint_mu)
    assert torch.all(on.mu[on.robots] == on.sampled_mu[:, None])
    assert torch.all(on.sampled_mu[:128] == 1.) and on.endpoint_mu_cohort.sum() == 96
    before = on.sampled_mu.clone()
    audit_before = on.pre_endpoint_mu.clone()
    ids = torch.tensor([128, 129, 320, 0])
    on(env, ids, **kwargs, endpoint_focus=True)
    rest = torch.ones(512, dtype=torch.bool)
    rest[ids] = False
    assert torch.equal(before[rest], on.sampled_mu[rest])
    assert torch.equal(audit_before[rest], on.pre_endpoint_mu[rest])
    assert on.sampled_mu[128] == .65 and on.sampled_mu[0] == 1.


def probe_pair():
    samples, ids, nominal, lower = fixture()
    samples[nominal] = 1.
    focused, endpoint = friction_endpoint_samples(samples, ids, nominal, lower, (.65, 1.1), True)
    off = dict(task="DoubleFeet-AlignedMemoryWalk-v6", num_envs=512, mu_range=[.65, 1.1],
               mu_split=.8, nominal_fraction=.25, nominal_cohort=nominal.tolist(),
               lower_mu_cohort=lower.tolist(), loaded_base_masses_kg=[1.3] * 512,
               solver_body_masses_kg=[[1.3]] * 512, actuator_parameters={"kp": [8.] * 512},
               actor_shape=[512, 270], critic_shape=[512, 47],
               rng_sha256={"cpu": "a" * 64, "cuda": "b" * 64},
               delay_steps={k: [0] * 512 for k in ("action", "gyro", "gravity", "q", "qd")},
               imu_action_lag_focus=False, imu_action_lag_focus_cohort=None,
               actual_delta_v=[[0.] * 6] * 512, mu_endpoint_focus=False,
               sampled_delta_v=[[0.] * 6] * 512,
               endpoint_mu_cohort=None, pre_endpoint_mu=None, sampled_mu=samples.tolist(),
               contact_world_ids=list(range(512)), contact_friction=[[v, v] for v in samples],
               accepted_preflight=True, contact_mu_pass=True, solver_mass_pass=True,
               impulse_pass=True)
    on = copy.deepcopy(off)
    on.update(mu_endpoint_focus=True, endpoint_mu_cohort=endpoint.tolist(),
              pre_endpoint_mu=samples.tolist(), sampled_mu=focused.tolist(),
              contact_friction=[[v, v] for v in focused])
    return off, on


def test_probe_comparison_rejects_changed_domains_draws_and_native_contact_tampering():
    off, on = probe_pair()
    assert compare_endpoint_probes(off, on)["endpoint_envs"] == 96
    for key, value in (("rng_sha256", {}), ("delay_steps", {}),
                       ("pre_endpoint_mu", [0.] * 512), ("imu_action_lag_focus", True),
                       ("contact_world_ids", list(range(511))),
                       ("contact_friction", [[1., 1.]] * 512),
                       ("endpoint_mu_cohort", [False] * 512), ("sampled_mu", [1.] * 512)):
        bad = copy.deepcopy(on)
        bad[key] = value
        with pytest.raises(ValueError):
            compare_endpoint_probes(off, bad)
