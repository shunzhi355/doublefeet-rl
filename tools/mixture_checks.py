"""Independent file-only recheck of startup mixture matrices and unchanged domains."""

import json
from pathlib import Path

import numpy as np

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES, load_specs
from doublefeet_rl.payload_inertia import tensor_from_principal
from tools.train_payload import sha


def verify_mixture_preflight(path, reference_probe):
    path = Path(path)
    m = json.loads(path.read_text())
    assert m["status"] == "awaiting_analysis" and m["no_training"]
    assert not m["accepted"] and m["first_active_full_properties_verified"]
    frozen = path.parent / "frozen"
    assert all(sha(frozen / n) == h for n, h in m["source_hashes"].items())
    rp = path.parent / "probe.json"
    assert sha(rp) == m["report_sha256"]
    probe = json.loads(rp.read_text())
    assert probe["accepted_preflight"] and probe["payload_first_physics_tick"] == 1
    dist = probe["payload_distribution"]
    ids, keys = np.array(dist["case_index"]), np.array(dist["stratum_key"])
    assert ids.shape == keys.shape == (512,) and set(ids) == {0, 1, 2}
    assert (
        dist["case_names"] == list(CASE_NAMES) and dist["mass_unchanged"] and dist["rng_unchanged"]
    )
    assert dist["metadata_sha256"] == list(METADATA_HASHES)
    for key in set(keys):
        counts = np.bincount(ids[keys == key], minlength=3)
        assert counts.max() - counts.min() <= 1
    specs = load_specs(frozen / "outputs/payload63_estimates")
    maximum = 0.0
    for phase in ("payload_initial_runtime", "payload_runtime"):
        runtime = probe[phase]
        assert runtime["num_envs"] == 512 and runtime["all_full_tensors_and_com_verified"]
        assert set(runtime["bodies"]) == set(specs[0]["bodies_after"])
        for name, actual in runtime["bodies"].items():
            targets = [specs[i]["bodies_after"][name] for i in ids]
            com = np.array([t["com_m"] for t in targets])
            tensors = np.stack(
                [
                    tensor_from_principal(t["diagonal_inertia_kg_m2"], t["principal_axes_xyzw"])
                    for t in targets
                ]
            )
            masses = np.array(actual["articulation"]["mass"])
            if name == "base_link":
                np.testing.assert_allclose(masses, probe["loaded_base_masses_kg"], rtol=0, atol=0)
            else:
                np.testing.assert_allclose(
                    masses, [t["mass_kg"] for t in targets], rtol=1e-5, atol=1e-7
                )
            for values in actual.values():
                np.testing.assert_allclose(values["mass"], masses, rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(values["com"], com, rtol=1e-5, atol=1e-7)
                np.testing.assert_allclose(values["inertia"], tensors, rtol=2e-4, atol=2e-9)
                maximum = max(
                    maximum, float(np.max(np.abs(np.asarray(values["inertia"]) - tensors)))
                )
    reference_probe = Path(reference_probe)
    previous_review_path = reference_probe.parent / "independent_review.json"
    assert (
        sha(previous_review_path)
        == "df7068acdf3cef56c1a6d57a95df2b32ced9bb5501d1dfa92ce73ecbb86679a4"
    )
    previous_review = json.loads(previous_review_path.read_text())
    previous_manifest_path = reference_probe.parent / "manifest.json"
    assert sha(previous_manifest_path) == previous_review["manifest_sha256"]
    previous_manifest = json.loads(previous_manifest_path.read_text())
    assert sha(reference_probe) == previous_manifest["payload_probe_sha256"]
    reference = json.loads(reference_probe.read_text())
    equal_fields = (
        "sampled_mu",
        "mu_range",
        "mu_split",
        "lower_mu_cohort",
        "endpoint_mu_cohort",
        "pre_endpoint_mu",
        "loaded_base_masses_kg",
        "solver_body_masses_kg",
        "actuator_parameters",
        "action_delay_steps",
        "delay_steps",
        "pre_focus_delay_steps",
        "nominal_cohort",
        "imu_action_lag_focus_cohort",
        "endpoint_lag_cohort",
        "upper_gyro_lag_cohort",
        "sampled_delta_v",
        "rng_sha256",
        "actor_shape",
        "critic_shape",
    )
    equal = {name: reference[name] == probe[name] for name in equal_fields}
    assert all(equal.values()), equal
    return dict(
        status="mixture512_full_properties_and_unchanged_domains_recomputed",
        manifest_sha256=sha(path),
        report_sha256=sha(rp),
        reference_probe_sha256=sha(reference_probe),
        case_counts=np.bincount(ids, minlength=3).tolist(),
        all_joint_strata_balanced=True,
        all11_bodies512_worlds3_backends_two_phases_recomputed=True,
        maximum_inertia_absolute_error=maximum,
        unchanged_fields=equal,
        no_training=True,
        accepted=False,
        hardware_qualified=False,
    )
