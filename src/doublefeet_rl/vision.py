"""Batched RGB-only line tracking; no world pose, map or segmentation labels.

The same ROI/segment/temporal-association logic can be ported to OpenMV. Offsets
are normalized IMAGE coordinates, positive left; they are not metres or radians.
"""

import torch


def _segments(gray, row, columns):
    """Original three-row segmentation, shared with local-direction witnesses."""
    width = gray.shape[-1]
    band = gray[:, row - 1:row + 2].mean(1)
    lo, hi = band.amin(-1, keepdim=True), band.amax(-1, keepdim=True)
    black = band < lo + 0.40 * (hi - lo)
    starts = black & ~torch.nn.functional.pad(black[:, :-1], (1, 0), value=False)
    ends = black & ~torch.nn.functional.pad(black[:, 1:], (0, 1), value=False)
    start_index = torch.where(starts, columns, 0).cummax(-1).values
    run_width = columns - start_index + 1
    candidate = (start_index + columns).float() / (width - 1) - 1.0
    candidate = -candidate  # positive image-left
    usable = ends & (run_width >= 1) & (run_width <= width * 0.15)
    usable &= (start_index > 1) & (columns < width - 2)
    usable &= (hi - lo) > 0.12
    usable &= black.float().mean(-1, keepdim=True) < 0.55
    return candidate, usable


def _direction_mask(gray, row, columns, candidate, roi_index):
    """Reject transverse stripe branches using nearby RGB rows, never map pose.

    At 160x120, witnesses are four pixels above/below the ROI. Near/middle
    slopes are bounded by 1.25 px/px; the far curved line gets 2.0 px/px.
    Bounds scale with image aspect, and witness distance with resolution.
    A nearby match on BOTH sides is mandatory; an unrelated distant line is
    not evidence that this candidate continues vertically.
    """
    _, height, width = gray.shape
    delta = max(2, round(height / 30))
    upper, lower = max(1, row - delta), min(height - 2, row + delta)
    matched, distances = [], []
    for witness_row in (upper, lower):
        witness, usable = _segments(gray, witness_row, columns)
        cost = (candidate[:, :, None] - witness[:, None, :]).abs()
        cost = torch.where(usable[:, None, :], cost, torch.full_like(cost, 10.0))
        distance, index = cost.min(-1)
        matched.append(witness.gather(1, index))
        distances.append(distance)
    pixels_per_normalized_unit = (width - 1) / 2
    slope = (matched[1] - matched[0]).abs() * pixels_per_normalized_unit / (lower - upper)
    limit = (2.0 if roi_index == 2 else 1.25) * (width / height) / (160 / 120)
    allowed_jump = limit * min(row - upper, lower - row) + 2 * width / 160
    return ((slope <= limit)
            & (distances[0] * pixels_per_normalized_unit <= allowed_jump)
            & (distances[1] * pixels_per_normalized_unit <= allowed_jump))


class LineTracker:
    def __init__(self, num_envs, device, rows=(0.78, 0.58, 0.38), max_frame_jump=None,
                 far_consistency_gate=None, direction_filter=False):
        if max_frame_jump is not None and not 0 < max_frame_jump <= 0.65:
            raise ValueError("Frame association gate must be in (0,0.65]")
        self.rows = rows
        self.max_frame_jump = max_frame_jump
        if far_consistency_gate is not None:
            if not 0 < far_consistency_gate <= 0.65:
                raise ValueError("Far consistency gate must be in (0,0.65]")
            if len(rows) != 3 or not 1 > rows[0] > rows[1] > rows[2] > 0:
                raise ValueError("Far consistency requires three descending image rows")
        self.far_consistency_gate = far_consistency_gate
        if not isinstance(direction_filter, bool):
            raise ValueError("Direction filter must be a bool")
        if direction_filter and (len(rows) != 3 or not 1 > rows[0] > rows[1] > rows[2] > 0):
            raise ValueError("Direction filter requires three descending image rows")
        self.direction_filter = direction_filter
        self.previous = torch.zeros(num_envs, len(rows), device=device)
        self.last_valid = torch.zeros_like(self.previous, dtype=torch.bool)
        self.has_track = torch.zeros_like(self.previous, dtype=torch.bool)

    def reset(self, ids):
        self.previous[ids] = 0
        self.last_valid[ids] = False
        self.has_track[ids] = False

    def detect(self, rgb):
        if rgb.ndim != 4 or rgb.shape[-1] < 3:
            raise ValueError("Expected RGB batch [N,H,W,3 or 4]")
        # Isaac Lab RGB is uint8. Float callers must provide [0,1] images.
        gray = rgb[..., :3].float().mean(-1)
        if rgb.dtype == torch.uint8:
            gray = gray / 255.0
        n, height, width = gray.shape
        if self.direction_filter and min(height, width) < 16:
            raise ValueError("Direction filter requires image dimensions >= 16")
        columns = torch.arange(width, device=rgb.device).expand(n, -1)
        centers, validity = [], []
        for i, fraction in enumerate(self.rows):
            row = min(height - 2, max(1, round(fraction * (height - 1))))
            candidate, usable = _segments(gray, row, columns)
            if self.direction_filter:
                usable &= _direction_mask(gray, row, columns, candidate, i)
            prediction = self.previous[:, i]
            if i:
                adjacent = centers[-1]
                prediction = torch.where(
                    self.last_valid[:, i], 0.6 * prediction + 0.4 * adjacent, adjacent
                )
            spatial_anchor = torch.zeros(n, device=rgb.device, dtype=torch.bool)
            if i == 2 and self.far_consistency_gate is not None:
                # A transverse start stripe can look like a thin segment in the
                # far ROI. Use two CURRENT near/middle detections to associate
                # the far ROI with the same curve, not that crossing stripe.
                # No anchors -> retain the existing temporal-only association.
                ratio = (self.rows[2] - self.rows[1]) / (self.rows[1] - self.rows[0])
                spatial = centers[1] + ratio * (centers[1] - centers[0])
                spatial_anchor = validity[0] & validity[1]
                prediction = torch.where(spatial_anchor, spatial, prediction)
                usable &= ~spatial_anchor[:, None] | (
                    (candidate - spatial[:, None]).abs() <= self.far_consistency_gate
                )
            if self.max_frame_jump is not None:
                # Keep acquired identity through a short missing ROI. Otherwise
                # a far line exiting the FOV can be replaced by its neighbour.
                # Trusted spatial anchors may recover a far ROI previously
                # attached to the stripe. Other ROIs keep the temporal gate.
                acquired = self.has_track[:, i] & ~spatial_anchor
                prediction = torch.where(acquired, self.previous[:, i], prediction)
                usable &= ~acquired[:, None] | (
                    (candidate - prediction[:, None]).abs() <= self.max_frame_jump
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
        self.has_track |= valid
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
