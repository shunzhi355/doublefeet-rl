"""Bounded visual offset compensation from three ground-plane ROI points only."""

import math

import torch


def circle_line_error(points, roi_valid):
    """Signed observed-line offset, positive left; no map or robot pose input.

    Fit a circle through three forward points. A nearly straight, low-residual
    line is a finite fallback. Reject implausible geometry instead of integrating
    a crossing stripe or a neighbouring lane.
    """
    if points.ndim != 3 or points.shape[1:] != (3, 2) or roi_valid.shape != points.shape[:2]:
        raise ValueError("Expected three ground points and ROI flags per camera")
    finite = torch.isfinite(points).all(dim=(1, 2))
    p = torch.nan_to_num(points)
    a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
    det = 2*(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    safe_det = torch.where(det.abs() > 1e-8, det, torch.ones_like(det))
    aa, bb = a.square().sum(-1), b.square().sum(-1)
    relative = torch.stack((aa*b[:, 1]-bb*a[:, 1], a[:, 0]*bb-b[:, 0]*aa), -1)
    relative = relative/safe_det[:, None]
    center = p[:, 0]+relative
    distance, radius = center.norm(dim=-1), relative.norm(dim=-1)
    constant = 2*(center*p[:, 0]).sum(-1)-p[:, 0].square().sum(-1)
    circle_offset = center[:, 1].sign()*constant/(distance+radius).clamp_min(1e-6)
    circle_ok = ((det.abs() > 1e-8) & (radius >= .3)
                 & (center[:, 1].abs()/distance.clamp_min(1e-6) > .7))
    x, y = p[..., 0], p[..., 1]
    dx = x-x.mean(-1, keepdim=True)
    slope = (dx*(y-y.mean(-1, keepdim=True))).sum(-1)/dx.square().sum(-1).clamp_min(1e-8)
    intercept = y.mean(-1)-slope*x.mean(-1)
    residual = (y-slope[:, None]*x-intercept[:, None]).abs().amax(-1)
    line_ok = (residual <= .005) & (slope.abs() <= .8)
    line_offset = intercept/torch.sqrt(1+slope.square())
    offset = torch.where(circle_ok, circle_offset, line_offset)
    valid = (finite & roi_valid.all(-1) & (x[:, 0] > .05)
             & (torch.diff(x, dim=-1) > .015).all(-1)
             & (p.abs() < 2).all(dim=(1, 2)) & (circle_ok | line_ok)
             & torch.isfinite(offset) & (offset.abs() <= .2))
    return torch.where(valid, offset, 0.), valid


class VisualIntegral:
    def __init__(self, num_envs, device, gain=.05, limit=.03, filter_s=.7):
        if any(not math.isfinite(v) or v <= 0 for v in (gain, limit, filter_s)):
            raise ValueError("Visual integral settings must be finite and positive")
        self.gain, self.limit, self.filter_s = gain, limit, filter_s
        self.bias = torch.zeros(num_envs, device=device)
        self.filtered_error = torch.zeros_like(self.bias)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.bias[ids] = 0
        self.filtered_error[ids] = 0

    def update(self, error, valid, base_yaw, yaw_limit, dt):
        if not math.isfinite(dt) or dt <= 0 or yaw_limit <= 0:
            raise ValueError("Need a positive control timestep and yaw limit")
        if error.shape != self.bias.shape or valid.shape != error.shape:
            raise ValueError("One offset and validity per robot required")
        valid = valid & torch.isfinite(error) & torch.isfinite(base_yaw)
        alpha = 1-math.exp(-dt/self.filter_s)
        filtered = self.filtered_error+alpha*(error.clamp(-.08, .08)-self.filtered_error)
        self.filtered_error.copy_(torch.where(valid, filtered, self.filtered_error))
        delta = self.gain*dt*self.filtered_error
        proposed = (self.bias+delta).clamp(-self.limit, self.limit)
        saturated = (((base_yaw+proposed > yaw_limit) & (delta > 0))
                     | ((base_yaw+proposed < -yaw_limit) & (delta < 0)))
        self.bias.copy_(torch.where(valid & ~saturated, proposed, self.bias))
        return self.bias
