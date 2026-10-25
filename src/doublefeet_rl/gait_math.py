"""Two-foot timing functions usable without the simulator."""

import math

import torch


def is_moving(velocity):
    return (velocity[:, :2] != 0).any(-1) | (velocity[:, 2].abs() > 0.02)


def foot_phase(phase, duty):
    raw = (phase[:, None] + phase.new_tensor([0.0, 0.5])) % 1.0
    duty = duty[:, None]
    return torch.where(raw < duty, 0.5 * raw / duty, 0.5 + 0.5 * (raw - duty) / (1.0 - duty))


def stance_probability(phase, width=0.04):
    cdf = torch.distributions.Normal(0.0, width).cdf
    return cdf(phase) * (1 - cdf(phase - 0.5)) + cdf(phase - 1) * (1 - cdf(phase - 1.5))


def clock(phase, moving):
    return torch.sin(2 * math.pi * phase) * moving[:, None]


def clearance_target(phase, clearance):
    swing = ((phase - 0.5) * 2).clamp(0, 1)
    return clearance[:, None] * (1 - (2 * swing - 1).abs())


def velocity_tracking_score(error_xy, forward_std=0.02, lateral_std=0.08):
    """Track forward speed while allowing bounded lateral weight-transfer motion."""
    if min(forward_std, lateral_std) <= 0 or not all(
        math.isfinite(x) for x in (forward_std, lateral_std)
    ):
        raise ValueError("Velocity tolerances must be finite and positive")
    scaled = error_xy / error_xy.new_tensor([forward_std, lateral_std])
    return torch.exp(-scaled.square().sum(-1))


def yaw_tracking_cost(error, tolerance=0.08):
    """Squared tracking error, capped only beyond five tolerance units.

    Unlike an exponential score, this keeps penalising intermittent yaw bursts
    throughout the gait-quality range. The cap bounds rewards after a bad fall.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Yaw tolerance must be finite and positive")
    return (error / tolerance).square().clamp_max(25.0)


def forward_tracking_cost(error, tolerance=0.03):
    """Forward-speed MSE in m/s, capped beyond five tolerance units after falls.

    Only longitudinal error belongs here: lateral weight transfer is not stopped.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Forward tolerance must be finite and positive")
    return (error / tolerance).square().clamp_max(25.0)


def weight_transfer_probe(phase, duty, roll_amplitude=0.10, hip_amplitude=0.35):
    """Untrained, open-loop diagnostic targets; NOT a deployable walking controller.

    Counter-rotate hip/knee to keep pitch flat, and alternate ankle roll to test
    lateral weight transfer. All outputs stay inside the current action scales.
    """
    if not 0 <= roll_amplitude <= 0.25 or not 0 <= hip_amplitude <= 0.4:
        raise ValueError("Probe amplitudes must stay inside the current action ranges")
    feet = foot_phase(phase, duty)
    swing = ((feet - 0.5) * 2).clamp(0, 1)
    bend = hip_amplitude * torch.sin(math.pi * swing)
    roll = roll_amplitude * torch.sin(2 * math.pi * phase)
    result = phase.new_zeros((*phase.shape, 10))
    result[..., 1] = bend[..., 0]
    result[..., 2] = -bend[..., 0]
    result[..., 5] = -bend[..., 1]
    result[..., 6] = bend[..., 1]
    result[..., 3] = -roll
    result[..., 7] = roll
    return result


def sole_rectangle_minimum(center_height, local_x_world_z, local_y_world_z, size_xy):
    """Exact minimum height of the four corners of a rectangular sole bottom."""
    return center_height - 0.5 * (
        local_x_world_z.abs() * size_xy[..., 0] + local_y_world_z.abs() * size_xy[..., 1]
    )


def core_clearance_cost(phase, height, moving, clearance=.003, tolerance=.002):
    """Physical toe-edge margin in the central60percent of swing; no idle/stance penalty."""
    if not 0 < clearance <= .01 or not 0 < tolerance <= .01:
        raise ValueError("Use positive millimetre-scale clearance/tolerance")
    core = (phase >= .6) & (phase <= .9) & moving[:, None]
    shortfall = ((clearance - height).clamp_min(0) / tolerance).square().clamp_max(9.)
    return (shortfall * core).mean(-1)


def raw_excess_cost(raw):
    """Only genuinely out-of-range requested actions; does not clip or modify them."""
    return (raw.abs() - 1.).clamp_min(0).mean(-1).clamp_max(2.)
