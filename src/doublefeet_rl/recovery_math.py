"""Dense recovery shaping, separate from the unchanged strict standing acceptance gate."""

import torch


def hold_score(vertical, height, linear_velocity, angular_velocity, q, feet, others):
    tilt = torch.acos(vertical.clamp(-1, 1))
    error = (
        (tilt / 0.3).square()
        + ((height - 0.18127281022505706) / 0.04).square()
        + (linear_velocity / 0.05).square().sum(-1)
        + (angular_velocity / 0.3).square().sum(-1)
        + (q / 0.35).square().mean(-1)
        + (others / 10.0).square().sum(-1)
    )
    support = (feet / 0.5).clamp(0, 1).prod(-1)
    return torch.exp(-error.clamp_max(80)) * support
