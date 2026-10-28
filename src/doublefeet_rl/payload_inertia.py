"""Finite rigid-payload mass properties, independent of simulator conventions."""

import math

import numpy as np


def vector3(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite three-vector")
    return result


def positive_mass(value):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite mass")
    return float(value)


def physical_inertia(value, *, allow_zero=False):
    result = np.asarray(value, dtype=float)
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("Expected finite3x3 inertia")
    if not np.allclose(result, result.T, rtol=0, atol=1e-12):
        raise ValueError("Inertia must be symmetric")
    values = np.linalg.eigvalsh(result)
    if allow_zero and np.array_equal(result, np.zeros((3, 3))):
        return result
    if values[0] <= 0 or values[-1] > values[:2].sum() + 1e-12:
        raise ValueError("Inertia must be positive and satisfy the triangle inequality")
    return result


def box_inertia(mass, dimensions):
    mass, d = positive_mass(mass), vector3(dimensions)
    if np.all(d == 0):
        return np.zeros((3, 3))  # explicit point-mass contrast, never inferred dimensions
    if np.any(d <= 0):
        raise ValueError("Dimensions must be all positive or all zero for the point control")
    return np.diag(mass / 12 * (np.sum(d * d) - d * d))


def parallel_axis(mass, displacement):
    d = vector3(displacement)
    return positive_mass(mass) * (np.dot(d, d) * np.eye(3) - np.outer(d, d))


def quaternion_matrix_xyzw(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.dot(q, q), 1):
        raise ValueError("Expected unit quaternion in xyzw order")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quaternion_xyzw(rotation):
    r = np.asarray(rotation, dtype=float)
    if (
        r.shape != (3, 3)
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-10, rtol=0)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected a proper rotation matrix")
    q = np.zeros(4)
    if np.trace(r) > 0:
        s = math.sqrt(1 + np.trace(r)) * 2
        q[:] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + r[i, i] - r[j, j] - r[k, k]) * 2
        q[i], q[j], q[k], q[3] = (
            s / 4,
            (r[j, i] + r[i, j]) / s,
            (r[k, i] + r[i, k]) / s,
            (r[k, j] - r[j, k]) / s,
        )
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def tensor_from_principal(diagonal, axes_xyzw):
    values = vector3(diagonal)
    r = quaternion_matrix_xyzw(axes_xyzw)
    return physical_inertia(r @ np.diag(values) @ r.T)


def compact_inertia(tensor):
    value = physical_inertia(tensor)
    return value[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].tolist()


def expand_compact_inertia(compact):
    value = np.asarray(compact, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("Expected finite xx,yy,zz,xy,xz,yz inertia")
    xx, yy, zz, xy, xz, yz = value
    return physical_inertia([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def combine_payload(base_mass, base_center, base_inertia, added_mass, center, dimensions):
    """Combine about the NEW combined CoM, applying both parallel-axis terms."""
    base_mass, added_mass = positive_mass(base_mass), positive_mass(added_mass)
    old_center, center = vector3(base_center), vector3(center)
    original = physical_inertia(base_inertia)
    payload = box_inertia(added_mass, dimensions)
    total = base_mass + added_mass
    com = (base_mass * old_center + added_mass * center) / total
    tensor = physical_inertia(
        original
        + parallel_axis(base_mass, old_center - com)
        + payload
        + parallel_axis(added_mass, center - com)
    )
    values, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    quaternion = matrix_quaternion_xyzw(axes)
    np.testing.assert_allclose(
        tensor_from_principal(values, quaternion), tensor, rtol=1e-10, atol=1e-12
    )
    return dict(
        mass_kg=total,
        com_m=com.tolist(),
        inertia_body_kg_m2=tensor.tolist(),
        diagonal_inertia_kg_m2=values.tolist(),
        principal_axes_xyzw=quaternion.tolist(),
        payload_intrinsic_inertia_body_kg_m2=payload.tolist(),
    )
