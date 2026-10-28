"""Calibrated image-to-ground steering; no world pose or map input.

The ground is locally flat and base height is a nominal calibration constant,
not an online simulator measurement. Gravity is a fused IMU/AHRS estimate.
Camera mount convention: +X optical forward, +Y image-left, +Z image-up.
"""

import math

import torch


def pursuit_image_target(near, far, centers, roi_valid, index=2, use_raw=True):
    """Choose a measured ROI, falling back to the existing three-row line fit."""
    if type(index) is not int or index not in (0, 1, 2):
        raise ValueError("Pursuit ROI must be an integer0,1 or2")
    if centers.shape != (*near.shape, 3) or roi_valid.shape != centers.shape:
        raise ValueError("Need three image ROI centres per robot")
    fitted = near if index == 0 else far if index == 2 else (near+far)/2
    return torch.where(roi_valid[:, index], centers[:, index], fitted) if use_raw else fitted


def ground_target(
    image_left,
    pixel_row,
    image_width,
    intrinsic,
    gravity_body,
    camera_position,
    camera_quaternion_xyzw,
    nominal_base_height,
):
    """Back-project an image point to gravity-level forward/left metres.

    Returns [N,2] points and [N] validity. Invalid/upward rays yield zero,
    never a fabricated straight-ahead valid target. Intrinsics may be shared.
    """
    if image_width < 2 or nominal_base_height <= 0:
        raise ValueError("Need positive nominal height and image width >= 2")
    device, dtype = image_left.device, image_left.dtype
    k = torch.as_tensor(intrinsic, device=device, dtype=dtype)
    row = torch.as_tensor(pixel_row, device=device, dtype=dtype)
    origin = torch.as_tensor(camera_position, device=device, dtype=dtype)
    quat = torch.as_tensor(camera_quaternion_xyzw, device=device, dtype=dtype)
    normal_length = gravity_body.norm(dim=-1, keepdim=True)
    normal = -gravity_body / normal_length.clamp_min(1e-6)
    u = (1 - image_left) * (image_width - 1) / 2
    fx, fy = k[..., 0, 0], k[..., 1, 1]
    ray = torch.stack(
        (
            torch.ones_like(image_left),
            -(u - k[..., 0, 2]) / fx.clamp_min(1e-6),
            (-(row - k[..., 1, 2]) / fy.clamp_min(1e-6)).expand_as(image_left),
        ),
        -1,
    )
    quat_norm = quat.norm(dim=-1, keepdim=True)
    quat = quat / quat_norm.clamp_min(1e-6)
    qv = quat[..., :3].expand_as(ray)
    ray = ray + 2 * torch.linalg.cross(qv, torch.linalg.cross(qv, ray) + quat[..., 3:] * ray)
    incidence = (normal * ray).sum(-1)
    height = nominal_base_height + (normal * origin).sum(-1)
    distance = -height / incidence.clamp_max(-1e-6)
    point = origin + distance[:, None] * ray
    forward = torch.zeros_like(normal)
    forward[:, 0] = 1
    forward = forward - normal * normal[:, :1]
    forward_norm = forward.norm(dim=-1, keepdim=True)
    forward = forward / forward_norm.clamp_min(1e-6)
    left = torch.linalg.cross(normal, forward)
    xy = torch.stack(((point * forward).sum(-1), (point * left).sum(-1)), -1)
    valid = (
        torch.isfinite(xy).all(-1)
        & torch.isfinite(image_left)
        & (image_left.abs() <= 1)
        & (fx > 0)
        & (fy > 0)
        & (quat_norm.squeeze(-1) > 1e-6)
        & (normal_length.squeeze(-1) > 1e-6)
        & (normal[:, 2] > 0.5)
        & (forward_norm.squeeze(-1) > 1e-6)
        & (height > 0)
        & (incidence < -1e-4)
        & (xy[:, 0] > 0.05)
        & (xy.norm(dim=-1) < 2.0)
    )
    return torch.where(valid[:, None], xy, 0.0), valid


def pursuit_yaw(target_xy, forward_speed, yaw_limit, gain=1.0):
    """Curvature of the circle through the origin and visible target, times vx."""
    if yaw_limit <= 0 or gain <= 0:
        raise ValueError("Yaw limit and gain must be positive")
    curvature = 2 * target_xy[:, 1] / target_xy.square().sum(-1).clamp_min(1e-6)
    return (gain * forward_speed * curvature).clamp(-yaw_limit, yaw_limit)


def heading_to_body_yaw(heading_rate, gravity_body, pitch_rate):
    """Convert ground-heading rate to the body-z gyro target used by the actor.

    Euler kinematics: yaw_dot=(omega_y*sin(roll)+omega_z*cos(roll))/cos(pitch).
    Use normalized body gravity directly; no world heading or robot pose is read.
    """
    length = gravity_body.norm(dim=-1)
    g = gravity_body/length[:, None].clamp_min(1e-6)
    value = -((g[:, 1].square()+g[:, 2].square())*heading_rate+g[:, 1]*pitch_rate)
    value = value/g[:, 2].clamp_max(-1e-6)
    valid = ((length > 1e-6) & (g[:, 2] < -.5) & torch.isfinite(g).all(-1)
             & torch.isfinite(heading_rate) & torch.isfinite(pitch_rate))
    return torch.where(valid, value, heading_rate), valid


class BodyYawCorrection:
    """Low-pass only the heading/body coupling; keep pursuit steering immediate."""

    def __init__(self, num_envs, device, filter_s=1., limit=.03):
        if any(not math.isfinite(v) or v <= 0 for v in (filter_s, limit)):
            raise ValueError("Body correction requires positive finite filter time and limit")
        self.filter_s, self.limit = filter_s, limit
        self.correction = torch.zeros(num_envs, device=device)

    def reset(self, env_ids=None):
        self.correction[slice(None) if env_ids is None else env_ids] = 0

    def update(self, heading_rate, body_rate, valid, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Positive finite timestep required")
        if heading_rate.shape != self.correction.shape or body_rate.shape != heading_rate.shape:
            raise ValueError("One heading and body rate per environment required")
        valid = valid & torch.isfinite(heading_rate) & torch.isfinite(body_rate)
        alpha = 1-math.exp(-dt/self.filter_s)
        proposed = self.correction+alpha*(body_rate-heading_rate-self.correction)
        self.correction.copy_(torch.where(valid, proposed.clamp(-self.limit, self.limit),
                                         self.correction))
        return torch.where(valid, heading_rate+self.correction, heading_rate)
