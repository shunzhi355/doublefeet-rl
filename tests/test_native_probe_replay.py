import copy

import pytest
from test_three_quarter_gyro_focus import three_quarter_pair
from tools.lag_focus_checks import compare_half_gyro_replay


def replay_pair():
    previous, _ = three_quarter_pair()
    previous.update(upper_gyro_lag_half_focus=True, contact_count=1024,
                    contact_world_ids=list(range(512)) * 2,
                    contact_geom_ids=[[0, 5]] * 512 + [[0, 11]] * 512)
    previous["contact_friction"] = [[v, v, .005, .0001, .0001]
                                    for v in previous["sampled_mu"]] * 2
    previous["sampled_delta_v"] = [[0.] * 6 if i < 128 else [.02, -.01, 0., 0., 0., 0.]
                                   for i in range(512)]
    previous["actual_delta_v"] = copy.deepcopy(previous["sampled_delta_v"])
    previous.pop("upper_gyro_lag_three_quarter_focus")
    replay = copy.deepcopy(previous)
    replay["upper_gyro_lag_three_quarter_focus"] = False
    return previous, replay


def test_native_replay_permits_only_joint_contact_permutation_and_bounded_impulse_residual():
    a, b = replay_pair()
    for k in ("contact_world_ids", "contact_geom_ids", "contact_friction"):
        b[k].reverse()
    b["actual_delta_v"][134][0] += 2e-9
    saved = copy.deepcopy((a, b))
    result = compare_half_gyro_replay(a, b)
    assert result["accepted_preflight"] and result["contact_record_multiset_exact"]
    assert result["all_historical_nonvolatile_fields_equal"]
    assert not result["contact_order_equal"] and not result["actual_delta_v_equal"]
    assert result["impulse_absolute_tolerance"] == 1e-5
    assert result["max_impulse_replay_difference"] == pytest.approx(2e-9)
    assert (a, b) == saved


@pytest.mark.parametrize("field,index,value", [
    ("contact_world_ids", 0, 1), ("contact_world_ids", 0, -1),
    ("contact_geom_ids", 0, [0, 11]), ("contact_geom_ids", 0, [5, 0]),
    ("contact_geom_ids", 0, [0]),
    ("contact_friction", 0, [1., 1., .004, .0001, .0001]),
    ("contact_friction", 0, [1.01, 1.01, .005, .0001, .0001]),
    ("contact_friction", 0, [1., 1., float("nan"), .0001, .0001]),
    ("actual_delta_v", 134, [.02002, -.01, 0., 0., 0., 0.]),
    ("actual_delta_v", 134, [float("nan"), -.01, 0., 0., 0., 0.]),
    ("actual_delta_v", 134, [.02, -.01, 1e-9, 0., 0., 0.]),
    ("actual_delta_v", 0, [1e-9, 0., 0., 0., 0., 0.]),
    ("actual_delta_v", 134, [.02, -.01]),
])
def test_native_replay_rejects_changed_physics_or_malformed_measurement(field, index, value):
    a, b = replay_pair()
    b[field][index] = value
    with pytest.raises(ValueError):
        compare_half_gyro_replay(a, b)


def test_native_replay_preserves_multiplicity_all_metadata_and_full_lengths():
    a, b = replay_pair()
    for key in a:
        bad = copy.deepcopy(b)
        del bad[key]
        with pytest.raises(ValueError):
            compare_half_gyro_replay(a, bad)
    for key in ("contact_world_ids", "contact_geom_ids", "contact_friction", "actual_delta_v"):
        bad = copy.deepcopy(b)
        bad[key].pop()
        with pytest.raises(ValueError):
            compare_half_gyro_replay(a, bad)
    bad = copy.deepcopy(b)
    bad["contact_geom_ids"][512] = [0, 5]  # Same set of pairs, wrong multiplicity for world0.
    with pytest.raises(ValueError, match="multiset"):
        compare_half_gyro_replay(a, bad)
    for field in ("contact_mu_pass", "solver_mass_pass", "impulse_pass"):
        bad_a, bad_b = copy.deepcopy(a), copy.deepcopy(b)
        bad_a[field] = bad_b[field] = False
        with pytest.raises(ValueError, match="incomplete"):
            compare_half_gyro_replay(bad_a, bad_b)


def test_native_replay_never_accepts_changed_sampled_impulse_rng_domain_or_delay():
    a, b = replay_pair()
    mutations = [("sampled_delta_v", [[0.] * 6] * 512),
                 ("rng_sha256", {"cpu": "c" * 64, "cuda": "b" * 64}),
                 ("loaded_base_masses_kg", [1.4] * 512),
                 ("sampled_mu", [1.] * 512), ("delay_steps", {}),
                 ("pre_focus_delay_steps", {}), ("actuator_parameters", {})]
    for key, value in mutations:
        with pytest.raises(ValueError, match="evidence changed"):
            compare_half_gyro_replay(a, b | {key: value})
