"""Fixed15% training-only support focus; legacy v7 retains its0..10% guard."""

import torch

from doublefeet_rl.support_yaw import support_yaw_cost


def support_yaw15_cost(error, force_n, desired_contact, tolerance=0.06):
    """Never discount base yaw error; no configurable unbounded gain or actor input."""
    # Reuse legacy shape validation and the exact original capped yaw cost.
    base = support_yaw_cost(error, force_n, desired_contact, tolerance, extra_fraction=0.0)
    loaded = 1.0 - torch.exp(-(force_n / 0.5).square())
    gate = torch.maximum(loaded.prod(-1), desired_contact.clamp(0, 1).prod(-1))
    return base * (1.0 + 0.15 * gate)
