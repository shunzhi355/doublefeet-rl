"""Training-only soft landing cost at all four sole corners, in world metres/seconds.

No contact query, sensor input, history, RNG, action clipping or physics change.
The0.04m/s allowance is reward shaping, NOT a measured hardware safety limit.
"""

import torch


def corner_vertical_states(height, velocity_z, x_axis, y_axis, angular_velocity, sizes):
    """Vertical corner heights/velocities about the existing sole reference point."""
    if (height.ndim != 2 or height.shape[-1] != 2 or velocity_z.shape != height.shape
            or any(v.shape != (*height.shape, 3) for v in (x_axis, y_axis, angular_velocity))
            or sizes.shape != (2, 2)):
        raise ValueError("Require N-by-two feet, world axes/omega, and two planar sole sizes")
    signs = height.new_tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    delta = sizes[:, None, :] * signs[None] * .5
    dx, dy = delta[..., 0][None], delta[..., 1][None]
    corners = height[..., None] + x_axis[..., 2, None] * dx + y_axis[..., 2, None] * dy
    wx = torch.cross(angular_velocity, x_axis, dim=-1)[..., 2, None]
    wy = torch.cross(angular_velocity, y_axis, dim=-1)[..., 2, None]
    vertical = velocity_z[..., None] + wx * dx + wy * dy
    return corners, vertical


def soft_landing_cost(corner_height, corner_velocity_z, moving):
    """Fixed bounded cost: downward excess near the ground, averaged over corners.

exp(-(max(height,0)/.006)^2) * min((max(-vz-.04,0)/.04)^2,25).
Average four corners, sum two feet; cost in[0,50], zero when not moving.
Do not exclude late/early contacts or change the existing clearance/support costs.
"""
    if (corner_height.ndim != 3 or corner_height.shape[1:] != (2, 4)
            or corner_velocity_z.shape != corner_height.shape
            or moving.shape != corner_height.shape[:1] or moving.dtype != torch.bool):
        raise ValueError("Require N-by-two-by-four corner states and a boolean moving vector")
    near_ground = torch.exp(-(corner_height.clamp_min(0) / .006).square())
    descent = ((-corner_velocity_z - .04).clamp_min(0) / .04).square().clamp_max(25)
    return (near_ground * descent).mean(-1).sum(-1) * moving
