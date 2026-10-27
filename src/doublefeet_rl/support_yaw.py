"""Bounded training-only support-conditioned yaw cost; no observation or gate changes."""

import math

import torch

from doublefeet_rl.gait_math import yaw_tracking_cost


def support_yaw_cost(error, force_n, desired_contact, tolerance=0.06, extra_fraction=0.1):
    """At most10% extra cost, never a discount of the original yaw cost.

    Smooth actual double support catches contact timing offsets. The forecast
    clock contribution cannot be removed simply by unloading a foot. This does
    not eliminate all reward-gaming risk; unchanged support/clearance gates and
    original support reward remain mandatory.
    """
    if not math.isfinite(extra_fraction) or not 0 <= extra_fraction <= 0.1:
        raise ValueError("Support focus must be bounded to0..10%")
    if force_n.shape != desired_contact.shape or force_n.shape != (*error.shape, 2):
        raise ValueError("Require two foot loads and desired contacts per yaw error")
    loaded = 1.0 - torch.exp(-(force_n / 0.5).square())
    gate = torch.maximum(loaded.prod(-1), desired_contact.clamp(0, 1).prod(-1))
    return yaw_tracking_cost(error, tolerance) * (1.0 + extra_fraction * gate)
