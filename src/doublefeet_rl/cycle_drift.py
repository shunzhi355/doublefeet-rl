"""Whole-cycle mean error separates sustained drift from alternating weight transfer."""

import torch


class CycleMeanError:
    """Fixed50-sample window, once per policy tick; reset only the selected worlds."""

    def __init__(self, num_envs, device="cpu", dtype=torch.float32):
        self.history = torch.zeros(50, num_envs, device=device, dtype=dtype)
        self.count = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.mean = torch.zeros(num_envs, device=device, dtype=dtype)
        self.index = 0
        self.step = None

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[:, ids] = 0
        self.count[ids] = 0
        self.mean[ids] = 0

    def update(self, error, step):
        if error.shape != self.mean.shape or error.dtype != self.mean.dtype:
            raise ValueError("One lateral velocity error per world, matching buffer dtype")
        if self.step == step:
            return self.mean
        if self.step is not None and step <= self.step:
            raise ValueError("Policy clock must advance monotonically")
        self.history[self.index].copy_(error)
        self.index = (self.index + 1) % 50
        self.count.add_(1).clamp_max_(50)
        # Small direct reduction avoids long-run drift in a recursively updated sum.
        self.mean.copy_(self.history.mean(0))
        self.step = step
        return self.mean


def cycle_drift_cost(mean_error, count, moving):
    """3mm/s mean-error scale, bounded25, enabled only after one complete window."""
    return (mean_error / .003).square().clamp_max(25) * (count == 50) * moving
