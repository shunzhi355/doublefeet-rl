"""Fixed training-only50Hz body-yaw first-difference cost, not a safety limit."""

import torch


def yaw_change_cost(current, previous):
    """0.02rad/s per20ms is a normalization, not a physical acceleration bound."""
    if current.shape != previous.shape or current.ndim != 1:
        raise ValueError("Require one current and previous body yaw rate per environment")
    return ((current - previous) / .02).square().clamp_max(25.)


class YawChangeHistory:
    """Reward-private history; no actor inputs, random draws or environment writes.

    Cache repeated queries at the same per-environment episode step. Reset only
    requested environments, then the first sample has zero cost. The second
    sample onwards uses actual body yaw, never noisy measurements or command
    changes. Returned values are independent of the private cache.
    """

    def __init__(self, prototype):
        if prototype.ndim != 1 or not prototype.is_floating_point():
            raise ValueError("Require a floating yaw vector")
        self.previous = torch.zeros_like(prototype)
        self.ready = torch.zeros_like(prototype, dtype=torch.bool)
        self.steps = torch.full_like(prototype, -1, dtype=torch.long)
        self.cached = torch.zeros_like(prototype)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0
        self.ready[ids] = False
        self.steps[ids] = -1
        self.cached[ids] = 0

    def update(self, velocity, episode_steps):
        if velocity.shape != self.previous.shape or episode_steps.shape != velocity.shape:
            raise ValueError("Require the original per-environment vector shapes")
        fresh = (episode_steps != self.steps) | ~self.ready
        cost = yaw_change_cost(velocity, self.previous) * self.ready
        value = torch.where(fresh, cost, self.cached)
        self.previous.copy_(torch.where(fresh, velocity, self.previous))
        self.steps.copy_(torch.where(fresh, episode_steps, self.steps))
        self.ready[:] = True
        self.cached.copy_(value)
        return value
