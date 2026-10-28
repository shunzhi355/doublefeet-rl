"""Composite CoM/inertia and estimated geometry must be explicit and reproducible."""

import importlib.util

import numpy as np
import pytest
from tools.preflight_payload63 import distribution_cases
from tools.prepare_distributed_payload import base_envelope, estimated_spec, prepare
from tools.probe_distributed_payload import (
    ActivePropertyObserver,
    expected_mass_contrast,
    verify_body,
)

from doublefeet_rl.payload_inertia import (
    box_inertia,
    combine_payload,
    compact_inertia,
    expand_compact_inertia,
    matrix_quaternion_xyzw,
    physical_inertia,
    quaternion_matrix_xyzw,
    tensor_from_principal,
)


def test_runtime_probe_rejects_rotated_tensor_with_same_eigenvalues():
    expected = dict(
        mass_kg=1,
        com_m=[0, 0, 0],
        diagonal_inertia_kg_m2=[0.01, 0.02, 0.025],
        principal_axes_xyzw=[0, 0, 0, 1],
    )
    assert verify_body(1, [0, 0, 0], np.diag([0.01, 0.02, 0.025]), expected) == 0
    with pytest.raises(AssertionError):
        verify_body(1, [0, 0, 0], np.diag([0.02, 0.01, 0.025]), expected)


def test_active_properties_checked_from_first_real_substep_without_warmup_or_reset_samples():
    class Observer:
        counter = start_counter = 100
        calls = 0

        def update(self, dt):
            self.calls += 1
            if dt:
                self.counter += 1
            return self.counter

    observer = Observer()
    wrapper = ActivePropertyObserver(observer, lambda: observer.counter)
    assert wrapper.update(0) == 100 and not wrapper.snapshots
    for tick in range(1, 13):
        assert wrapper.update(0.002) == 100 + tick
        wrapper.update(0)
    assert wrapper.snapshots == list(range(101, 111))
    assert observer.calls == 25 and observer.counter == 112


def test_existing_mass_endpoints_keep_full_inertia_com_and_metadata_unmodified():
    meta = dict(
        bodies_after={
            "base_link": dict(
                mass_kg=1.3,
                com_m=[0, 0, 0.004],
                diagonal_inertia_kg_m2=[0.001, 0.002, 0.0025],
                principal_axes_xyzw=[0, 0, 0, 1],
            ),
            "foot": dict(mass_kg=0.1),
        }
    )
    for delta in (-0.1, 0.1):
        expected = expected_mass_contrast(meta, delta)
        assert expected["base_link"]["mass_kg"] == pytest.approx(1.3 + delta)
        assert expected["foot"] == meta["bodies_after"]["foot"]
        for key in ("com_m", "diagonal_inertia_kg_m2", "principal_axes_xyzw"):
            assert expected["base_link"][key] == meta["bodies_after"]["base_link"][key]
    assert meta["bodies_after"]["base_link"]["mass_kg"] == 1.3
    with pytest.raises(ValueError):
        expected_mass_contrast(meta, 0.2)


def test_newton_compact_tensor_order_preserves_off_diagonal_signs():
    tensor = np.array([[0.02, 0.001, -0.002], [0.001, 0.025, 0.003], [-0.002, 0.003, 0.03]])
    compact = compact_inertia(tensor)
    assert compact == [0.02, 0.025, 0.03, 0.001, -0.002, 0.003]
    np.testing.assert_array_equal(expand_compact_inertia(compact), tensor)
    with pytest.raises(ValueError):
        expand_compact_inertia([1, 1, 1])


def test_preflight_separates_center_from_inertia_and_keeps_exact_control():
    cases = distribution_cases()
    assert len(cases) == 4 and cases[0]["exact_historical_asset"]
    assert [c["scale"] for c in cases] == [0, 0, 0.5, 1]
    assert all(c["center_mode"] == "cad-aabb-center" for c in cases[1:])
    assert all(not c["exact_historical_asset"] for c in cases[1:])


def test_centered_point_retains_original_tensor():
    original = np.diag([0.01, 0.02, 0.025])
    row = combine_payload(0.3, [0, 0, 0], original, 1, [0, 0, 0], [0, 0, 0])
    assert row["mass_kg"] == 1.3
    np.testing.assert_allclose(row["inertia_body_kg_m2"], original, atol=1e-12)
    assert row["com_m"] == [0, 0, 0]


def test_uniform_box_and_both_parallel_axis_terms():
    original = np.diag([0.01, 0.02, 0.025])
    row = combine_payload(1, [0, 0, 0], original, 2, [0.3, 0, 0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(row["com_m"], [0.2, 0, 0], atol=1e-12)
    expected = original + np.diag([2 * 0.13 / 12, 2 * 0.1 / 12 + 0.06, 2 * 0.05 / 12 + 0.06])
    np.testing.assert_allclose(row["inertia_body_kg_m2"], expected, atol=1e-12)


@pytest.mark.parametrize(
    "q",
    [
        [0, 0, 0, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0.5, 0.5, 0.5, 0.5],
        [0, 0, 2**-0.5, 2**-0.5],
    ],
)
def test_principal_axes_orientation_not_only_eigenvalues(q):
    r = quaternion_matrix_xyzw(q)
    np.testing.assert_allclose(quaternion_matrix_xyzw(matrix_quaternion_xyzw(r)), r, atol=1e-12)
    tensor = r @ np.diag([0.01, 0.02, 0.025]) @ r.T
    row = combine_payload(1, [0, 0, 0], tensor, 1, [0.03, -0.02, 0.01], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        tensor_from_principal(row["diagonal_inertia_kg_m2"], row["principal_axes_xyzw"]),
        row["inertia_body_kg_m2"],
        atol=1e-12,
    )


@pytest.mark.parametrize("dimensions", [[-1, 1, 1], [0, 1, 1], [float("nan"), 1, 1]])
def test_invalid_distribution_rejected(dimensions):
    with pytest.raises(ValueError):
        box_inertia(1, dimensions)


def test_nonphysical_tensor_and_rotation_rejected():
    with pytest.raises(ValueError):
        physical_inertia(np.diag([1, 1, 3]))
    with pytest.raises(ValueError):
        matrix_quaternion_xyzw(-np.eye(3))
    with pytest.raises(ValueError):
        quaternion_matrix_xyzw([0, 0, 0, 0])


def test_cad_frame_transform_and_explicit_sensitivity_not_calibration():
    envelope = base_envelope()
    np.testing.assert_allclose(
        envelope["dimensions_m"], [0.1052122414, 0.2209023535, 0.0603999943], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        envelope["center_m"], [-0.0044789400, 0.0001253380, 0.0055271850], rtol=0, atol=1e-9
    )
    assert not envelope["is_measured_payload_geometry"] and not envelope["is_cavity_geometry"]
    half = estimated_spec(envelope, 0.5, "cad-aabb-center")
    full = estimated_spec(envelope, 1, "cad-aabb-center")
    np.testing.assert_allclose(
        box_inertia(1, full["dimensions_m"]), 4 * box_inertia(1, half["dimensions_m"])
    )
    assert not full["hardware_calibrated"] and not full["geometry_changed"]
    assert estimated_spec(envelope, 0, "existing-com")["payload_center_body_m"] == [0, 0, 0]
    with pytest.raises(ValueError, match="outside"):
        estimated_spec(envelope, 1, "cad-aabb-center", [0, 0, 0.001])


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("pxr") is None, reason="USD unavailable")
@pytest.mark.parametrize(
    "scale,mode",
    [(0, "existing-com"), (0, "cad-aabb-center"), (0.5, "cad-aabb-center"), (1, "cad-aabb-center")],
)
def test_new_usd_changes_only_mass_properties_and_preserves_old_assets(tmp_path, scale, mode):
    target = tmp_path / "estimated.usd"
    row = prepare(target, scale=scale, center_mode=mode)
    assert row["all_other_usd_attribute_values_unchanged"]
    assert row["newton_and_standard_usd_inertia_synchronized"]
    np.testing.assert_allclose(
        expand_compact_inertia(row["newton_inertia_after_compact"]),
        row["combined_analytic"]["inertia_body_kg_m2"],
        rtol=0,
        atol=1e-12,
    )
    if scale or mode != "existing-com":
        assert row["newton_inertia_after_compact"] != row["newton_inertia_before_compact"]
    assert row["loaded_total_mass_kg"] == pytest.approx(row["original_total_mass_kg"] + 1)
    assert len(row["bodies_after"]) == 11
    with pytest.raises(ValueError, match="overwrite"):
        prepare(target, scale=scale, center_mode=mode)
