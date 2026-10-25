"""Track geometry for reset, rewards and evaluation, never for visual steering."""

import math

import torch

from doublefeet_rl.arena import SPEC


def track_projection(xy):
    """Return nearest midline point, clockwise unit tangent and signed radial error."""
    spine = torch.stack(
        (
            xy[..., 0].clamp(-SPEC.straight_length / 2, SPEC.straight_length / 2),
            torch.zeros_like(xy[..., 1]),
        ),
        dim=-1,
    )
    radial = xy - spine
    radius = radial.norm(dim=-1, keepdim=True)
    normal = radial / radius.clamp_min(1e-8)
    # The medial axis is ambiguous. Pick the upper straight deterministically.
    fallback = torch.zeros_like(normal)
    fallback[..., 1] = 1
    normal = torch.where(radius > 1e-8, normal, fallback)
    point = spine + SPEC.center_radius * normal
    tangent = torch.stack((normal[..., 1], -normal[..., 0]), dim=-1)
    return point, tangent, radius.squeeze(-1) - SPEC.center_radius


def sample_centerline(distance):
    """Clockwise arc-length parameterization, starting at the upper-left tangent."""
    length, radius = SPEC.straight_length, SPEC.center_radius
    s = torch.remainder(distance, SPEC.centerline_length)
    first = s < length
    second = (s >= length) & (s < length + math.pi * radius)
    third = (s >= length + math.pi * radius) & (s < 2 * length + math.pi * radius)
    right_angle = math.pi / 2 - (s - length) / radius
    left_angle = -math.pi / 2 - (s - 2 * length - math.pi * radius) / radius
    x = torch.where(first, -length / 2 + s, -length / 2 + radius * left_angle.cos())
    y = torch.where(first, torch.full_like(s, radius), radius * left_angle.sin())
    yaw = torch.where(first, torch.zeros_like(s), left_angle - math.pi / 2)
    x = torch.where(second, length / 2 + radius * right_angle.cos(), x)
    y = torch.where(second, radius * right_angle.sin(), y)
    yaw = torch.where(second, right_angle - math.pi / 2, yaw)
    x = torch.where(third, length / 2 - (s - length - math.pi * radius), x)
    y = torch.where(third, torch.full_like(s, -radius), y)
    yaw = torch.where(third, torch.full_like(s, -math.pi), yaw)
    return torch.stack((x, y), dim=-1), yaw


def centerline_distance(xy):
    """Clockwise arc coordinate of nearest centreline point, for evaluation only."""
    length, radius = SPEC.straight_length, SPEC.center_radius
    x, y = xy[..., 0], xy[..., 1]
    upper = x + length / 2
    lower = length + math.pi * radius + length / 2 - x
    right = length + radius * (math.pi / 2 - torch.atan2(y, x - length / 2))
    left = (
        2 * length
        + math.pi * radius
        + radius * torch.remainder(-math.pi / 2 - torch.atan2(y, x + length / 2), 2 * math.pi)
    )
    result = torch.where(y >= 0, upper, lower)
    result = torch.where(x > length / 2, right, result)
    result = torch.where(x < -length / 2, left, result)
    return torch.remainder(result, SPEC.centerline_length)
