"""Read-only root-frame algebra for diagnostics; never feeds an actor or controller."""

import numpy as np


def rotation_xyzw(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[-1:] != (4,) or not np.isfinite(q).all():
        raise ValueError("Finite xyzw quaternions required")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Nonzero quaternion required")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    return np.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), axis=-1).reshape(q.shape[:-1]+(3, 3))


def level_velocity(quaternion, velocity_world):
    """Horizontal forward/left are projected body+X and world-up cross forward."""
    rotation = rotation_xyzw(quaternion)
    velocity = np.asarray(velocity_world, dtype=np.float64)
    if velocity.shape != rotation.shape[:-2]+(3,) or not np.isfinite(velocity).all():
        raise ValueError("Matching finite3D velocities required")
    forward = rotation[..., :2, 0]
    norm = np.linalg.norm(forward, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Body forward axis must have a horizontal projection")
    forward = forward / norm
    left = np.stack((-forward[..., 1], forward[..., 0]), -1)
    return np.stack(((velocity[..., :2]*forward).sum(-1),
                     (velocity[..., :2]*left).sum(-1), velocity[..., 2]), -1)


def world_to_body(quaternion, velocity_world):
    rotation = rotation_xyzw(quaternion)
    velocity = np.asarray(velocity_world, dtype=np.float64)
    if velocity.shape != rotation.shape[:-2]+(3,) or not np.isfinite(velocity).all():
        raise ValueError("Matching finite3D velocities required")
    return np.einsum("...ji,...j->...i", rotation, velocity)
