"""Batched RGB-only line tracking; no world pose, map or segmentation labels.

The same ROI/segment/temporal-association logic can be ported to OpenMV. Offsets
are normalized IMAGE coordinates, positive left; they are not metres or radians.
"""

import torch


class LineTracker:
    def __init__(self, num_envs, device, rows=(0.78, 0.58, 0.38)):
        self.rows = rows
        self.previous = torch.zeros(num_envs, len(rows), device=device)
        self.last_valid = torch.zeros_like(self.previous, dtype=torch.bool)

    def reset(self, ids):
        self.previous[ids] = 0
        self.last_valid[ids] = False

    def detect(self, rgb):
        if rgb.ndim != 4 or rgb.shape[-1] < 3:
            raise ValueError("Expected RGB batch [N,H,W,3 or 4]")
        # Isaac Lab RGB is uint8. Float callers must provide [0,1] images.
        gray = rgb[..., :3].float().mean(-1)
        if rgb.dtype == torch.uint8:
            gray = gray / 255.0
        n, height, width = gray.shape
        columns = torch.arange(width, device=rgb.device).expand(n, -1)
        centers, validity = [], []
        for i, fraction in enumerate(self.rows):
            row = min(height - 2, max(1, round(fraction * (height - 1))))
            band = gray[:, row - 1:row + 2].mean(1)
            lo, hi = band.amin(-1, keepdim=True), band.amax(-1, keepdim=True)
            black = band < lo + 0.40 * (hi - lo)
            starts = black & ~torch.nn.functional.pad(black[:, :-1], (1, 0), value=False)
            ends = black & ~torch.nn.functional.pad(black[:, 1:], (0, 1), value=False)
            start_index = torch.where(starts, columns, 0).cummax(-1).values
            run_width = columns - start_index + 1
            candidate = (start_index + columns).float() / (width - 1) - 1.0
            # candidate is negative on the left; invert for robot-positive-left.
            candidate = -candidate
            usable = ends & (run_width >= 1) & (run_width <= width * 0.15)
            usable &= (start_index > 1) & (columns < width - 2)
            usable &= (hi - lo) > 0.12
            usable &= black.float().mean(-1, keepdim=True) < 0.55
            prediction = self.previous[:, i]
            if i:
                adjacent = centers[-1]
                prediction = torch.where(
                    self.last_valid[:, i], 0.6 * prediction + 0.4 * adjacent, adjacent
                )
            cost = (candidate - prediction[:, None]).abs()
            cost = torch.where(usable, cost, torch.full_like(cost, 10.0))
            best_cost, index = cost.min(-1)
            selected = candidate.gather(1, index[:, None]).squeeze(1)
            valid = best_cost < 0.65
            selected = torch.where(valid, selected, prediction)
            centers.append(selected)
            validity.append(valid)
        centers = torch.stack(centers, -1)
        valid = torch.stack(validity, -1)
        self.previous.copy_(torch.where(valid, centers, self.previous))
        self.last_valid.copy_(valid)
        # Fit the selected ROI centres; a transverse start stripe can invalidate one ROI.
        t = torch.linspace(-1, 1, len(self.rows), device=rgb.device)[None]
        weights = valid.float()
        count = weights.sum(-1).clamp_min(1)
        mean_t = (weights * t).sum(-1) / count
        mean_x = (weights * centers).sum(-1) / count
        dt = t - mean_t[:, None]
        slope = (weights * dt * (centers - mean_x[:, None])).sum(-1)
        slope /= (weights * dt.square()).sum(-1).clamp_min(1e-6)
        intercept = mean_x - slope * mean_t
        near, far = intercept - slope, intercept + slope
        confidence = weights.mean(-1)
        return near.clamp(-1, 1), far.clamp(-1, 1), confidence, centers, valid


def steering_from_image(near, far, yaw_limit=0.25):
    """Image-space P controller, radians/s output; gains require real-camera tuning."""
    return (0.35 * near + 0.8 * (far - near)).clamp(-yaw_limit, yaw_limit)
