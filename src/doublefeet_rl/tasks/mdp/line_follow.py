"""Camera-commanded locomotion. Ground-truth track state is reward/metric only."""

import math

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.arena import SPEC
from doublefeet_rl.navigation import sample_centerline, track_projection
from doublefeet_rl.parameters import model_metadata
from doublefeet_rl.vision import LineTracker, steering_from_image
from doublefeet_rl.visual_integral import VisualIntegral, circle_line_error
from doublefeet_rl.visual_servo import (
    BodyYawCorrection,
    ground_target,
    heading_to_body_yaw,
    pursuit_image_target,
    pursuit_yaw,
)


class CameraVelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.tracker = LineTracker(
            self.num_envs, self.device, max_frame_jump=cfg.tracker_max_jump,
            far_consistency_gate=cfg.tracker_far_consistency_gate,
            direction_filter=cfg.tracker_direction_filter,
        )
        self.near = torch.zeros(self.num_envs, device=self.device)
        self.far = torch.zeros_like(self.near)
        self.confidence = torch.zeros_like(self.near)
        self.lost_time = torch.zeros_like(self.near)
        self.age = torch.zeros_like(self.near)
        self.need_image = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        if cfg.steering_mode not in ("image_p", "ground_pursuit"):
            raise ValueError(f"Unknown steering mode: {cfg.steering_mode}")
        self.ground_target_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.ground_target_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pursuit_image_far = torch.zeros_like(self.far)
        self.pursuit_target_pixel = torch.zeros_like(self.far)
        if type(cfg.pursuit_target_roi) is not int or cfg.pursuit_target_roi not in (0, 1, 2):
            raise ValueError("Pursuit target ROI must be0,1 or2")
        self.visual_error = torch.zeros_like(self.far)
        self.visual_error_valid = torch.zeros_like(self.far, dtype=torch.bool)
        self.visual_integrator = None
        self.heading_yaw_rate = torch.zeros_like(self.far)
        self.body_yaw_target = torch.zeros_like(self.far)
        self.heading_pitch_rate = torch.zeros_like(self.far)
        self.heading_gravity = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_conversion_valid = torch.zeros_like(self.far, dtype=torch.bool)
        self.heading_filter = None
        if cfg.pursuit_body_yaw_compensation and cfg.steering_mode != "ground_pursuit":
            raise ValueError("Heading/body conversion requires ground pursuit")
        if not math.isfinite(cfg.pursuit_body_filter_s) or cfg.pursuit_body_filter_s < 0:
            raise ValueError("Body correction filter time cannot be negative")
        if cfg.pursuit_body_yaw_compensation and cfg.pursuit_body_filter_s > 0:
            self.heading_filter = BodyYawCorrection(
                self.num_envs, self.device, cfg.pursuit_body_filter_s,
                cfg.pursuit_body_filter_limit,
            )
        if cfg.visual_integral:
            if cfg.steering_mode != "ground_pursuit" or cfg.visual_integral_limit > cfg.yaw_limit:
                raise ValueError("Visual integral requires ground pursuit with bounded correction")
            self.visual_integrator = VisualIntegral(
                self.num_envs, self.device, cfg.visual_integral_gain,
                cfg.visual_integral_limit, cfg.visual_error_filter_s,
            )
        self.metrics = {
            name: torch.zeros_like(self.near)
            for name in ("cross_track_m", "forward_speed_m_s", "camera_confidence", "lost_time_s")
        }

    @property
    def command(self):
        return self._command

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device)
        if env_ids is not None:
            ids = ids[env_ids]
        return super().reset(ids)

    def _resample_command(self, env_ids):
        self._command[env_ids] = 0
        self.tracker.reset(env_ids)
        self.near[env_ids] = 0
        self.far[env_ids] = 0
        self.confidence[env_ids] = 0
        self.age[env_ids] = 0
        self.lost_time[env_ids] = 0
        self.need_image[env_ids] = True
        self.ground_target_xy[env_ids] = 0
        self.ground_target_valid[env_ids] = False
        self.pursuit_image_far[env_ids] = 0
        self.pursuit_target_pixel[env_ids] = 0
        self.visual_error[env_ids] = 0
        self.visual_error_valid[env_ids] = False
        self.heading_yaw_rate[env_ids] = 0
        self.body_yaw_target[env_ids] = 0
        self.heading_pitch_rate[env_ids] = 0
        self.heading_gravity[env_ids] = 0
        self.heading_conversion_valid[env_ids] = False
        if self.heading_filter is not None:
            self.heading_filter.reset(env_ids)
        if self.visual_integrator is not None:
            self.visual_integrator.reset(env_ids)

    def _update_command(self):
        # Camera captures at 25 Hz, policy acts at 50 Hz. No map pose is read here.
        if self._env.common_step_counter % 2 == 0 or self.need_image.any():
            image = self._env.scene["line_camera"].data.output["rgb"].torch
            near, far, confidence, centers, roi_valid = self.tracker.detect(image)
            self.near.copy_(near)
            self.far.copy_(far)
            self.confidence.copy_(confidence)
            self.need_image[:] = False
            if self.cfg.steering_mode == "ground_pursuit":
                camera = self._env.scene["line_camera"]
                if camera.cfg.offset.convention != "world":
                    raise ValueError("Ground pursuit requires world-convention camera mount")
                gravity = self._env.scene["ahrs_reference"].data.projected_gravity_b.torch
                far_pixel = pursuit_image_target(
                    near, far, centers, roi_valid, 2, self.cfg.pursuit_use_raw_far
                )
                self.pursuit_image_far.copy_(far_pixel)
                target_roi = getattr(self.cfg, "pursuit_target_roi", 2)
                target_pixel = far_pixel if target_roi == 2 else pursuit_image_target(
                    near, far, centers, roi_valid, target_roi, self.cfg.pursuit_use_raw_far
                )
                self.pursuit_target_pixel.copy_(target_pixel)
                point, valid_ray = ground_target(
                    target_pixel,
                    round(self.tracker.rows[target_roi] * (image.shape[1] - 1)),
                    image.shape[2],
                    camera.data.intrinsic_matrices.torch,
                    gravity,
                    camera.cfg.offset.pos,
                    camera.cfg.offset.rot,
                    self.cfg.nominal_base_height_m,
                )
                self.ground_target_xy.copy_(point)
                self.ground_target_valid.copy_(valid_ray)
                if self.visual_integrator is not None:
                    points, rays_valid = [], []
                    for i, fraction in enumerate(self.tracker.rows):
                        if i == target_roi:
                            p, good = point, valid_ray
                        else:
                            # Keep the integral's three original ROI rays. The
                            # pursuit lookahead alone changes in the new variant.
                            pixel = far_pixel if i == 2 else centers[:, i]
                            p, good = ground_target(
                                pixel, round(fraction*(image.shape[1]-1)), image.shape[2],
                                camera.data.intrinsic_matrices.torch, gravity,
                                camera.cfg.offset.pos, camera.cfg.offset.rot,
                                self.cfg.nominal_base_height_m,
                            )
                        points.append(p)
                        rays_valid.append(good)
                    error, good = circle_line_error(
                        torch.stack(points, 1), roi_valid & torch.stack(rays_valid, 1)
                    )
                    self.visual_error.copy_(error)
                    self.visual_error_valid.copy_(good)
        dt = self._env.step_dt
        valid = self.confidence >= 2.0 / 3.0 - 1e-5
        if self.cfg.steering_mode == "ground_pursuit":
            valid &= self.ground_target_valid
        self.lost_time[:] = torch.where(valid, 0.0, self.lost_time + dt)
        self.age += dt
        speed = self.cfg.target_speed * (self.age / self.cfg.ramp_time_s).clamp(0, 1)
        speed = torch.where(valid, speed, 0.0)
        yaw = steering_from_image(self.near, self.far, self.cfg.yaw_limit)
        if self.cfg.steering_mode == "ground_pursuit":
            yaw = pursuit_yaw(
                self.ground_target_xy, speed, self.cfg.yaw_limit, self.cfg.pursuit_yaw_gain
            )
            if self.visual_integrator is not None:
                correction = self.visual_integrator.update(
                    self.visual_error, self.visual_error_valid & valid & (self.age > 1.)
                    & (speed > .03), yaw, self.cfg.yaw_limit, dt,
                )
                yaw = (yaw+correction).clamp(-self.cfg.yaw_limit, self.cfg.yaw_limit)
            if self.cfg.pursuit_body_yaw_compensation:
                gravity = self._env.scene["ahrs_reference"].data.projected_gravity_b.torch
                pitch_rate = self._env.scene["imu"].data.ang_vel_b.torch[:, 1]
                self.heading_yaw_rate.copy_(yaw)
                self.heading_pitch_rate.copy_(pitch_rate)
                self.heading_gravity.copy_(gravity)
                yaw, good = heading_to_body_yaw(yaw, gravity, pitch_rate)
                if self.heading_filter is not None:
                    yaw = self.heading_filter.update(self.heading_yaw_rate, yaw, good, dt)
                yaw = yaw.clamp(-self.cfg.yaw_limit, self.cfg.yaw_limit)
                self.body_yaw_target.copy_(yaw)
                self.heading_conversion_valid.copy_(good)
        yaw = torch.where(valid, yaw, 0.0)
        self._command[:, 0] += (speed - self._command[:, 0]).clamp(
            -self.cfg.linear_accel * dt, self.cfg.linear_accel * dt
        )
        self._command[:, 1] = 0
        self._command[:, 2] += (yaw - self._command[:, 2]).clamp(
            -self.cfg.yaw_accel * dt, self.cfg.yaw_accel * dt
        )

    def _update_metrics(self):
        _, tangent, error = track_state(self._env)
        velocity = self._env.scene["robot"].data.root_link_lin_vel_w.torch[:, :2]
        self.metrics["cross_track_m"].copy_(error.abs())
        self.metrics["forward_speed_m_s"].copy_((velocity * tangent).sum(-1))
        self.metrics["camera_confidence"].copy_(self.confidence)
        self.metrics["lost_time_s"].copy_(self.lost_time)


@configclass
class CameraVelocityCommandCfg(CommandTermCfg):
    class_type: type = CameraVelocityCommand
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    target_speed: float = 0.06
    yaw_limit: float = 0.25
    ramp_time_s: float = 1.0
    linear_accel: float = 0.08
    yaw_accel: float = 0.5
    # Opt-in comparison. Preserve previous experiments and their checkpoints.
    steering_mode: str = "image_p"
    tracker_max_jump: float | None = None
    tracker_far_consistency_gate: float | None = None
    tracker_direction_filter: bool = False
    pursuit_use_raw_far: bool = False
    pursuit_target_roi: int = 2
    pursuit_yaw_gain: float = 1.0
    pursuit_body_yaw_compensation: bool = False
    pursuit_body_filter_s: float = 0.0
    pursuit_body_filter_limit: float = .03
    nominal_base_height_m: float = model_metadata()["nominal_root_height_m"]
    visual_integral: bool = False
    visual_integral_gain: float = .05
    visual_integral_limit: float = .03
    visual_error_filter_s: float = .7
    debug_vis: bool = False


def reset_on_track(env, env_ids, lateral_range=0.015, yaw_range=0.08, randomize=True):
    robot = env.scene["robot"]
    n = len(env_ids)
    if randomize:
        distance = torch.rand(n, device=env.device) * SPEC.centerline_length
    else:
        distance = torch.full((n,), 0.15, device=env.device)
    xy, yaw = sample_centerline(distance)
    offset = torch.empty(n, device=env.device).uniform_(-lateral_range, lateral_range)
    xy += torch.stack((-yaw.sin(), yaw.cos()), -1) * offset[:, None]
    yaw += torch.empty(n, device=env.device).uniform_(-yaw_range, yaw_range)
    root = robot.data.default_root_state.torch[env_ids].clone()
    root[:, :2] = xy
    root[:, :3] += env.scene.env_origins[env_ids]
    root[:, 3:7] = torch.stack(
        (torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin(), (yaw / 2).cos()), -1
    )
    root[:, 7:13] = 0
    robot.write_root_pose_to_sim_index(root_pose=root[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=root[:, 7:13], env_ids=env_ids)


def track_state(env):
    xy = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return track_projection(xy)


def constant_track_speed(env, target_speed=0.06, std=0.025):
    _, tangent, _ = track_state(env)
    velocity = env.scene["robot"].data.root_link_lin_vel_w.torch[:, :2]
    target = tangent * target_speed
    return torch.exp(-(velocity - target).square().sum(-1) / std**2)


def centered_progress(env, target_speed=0.06, width=0.10):
    _, tangent, error = track_state(env)
    velocity = env.scene["robot"].data.root_link_lin_vel_w.torch[:, :2]
    progress = (velocity * tangent).sum(-1) / target_speed
    return torch.exp(-(error / width).square()) * progress.clamp(-1, 1)


def off_track(env, max_error=0.23):
    return track_state(env)[2].abs() > max_error


def line_lost(env, timeout=1.0):
    return env.command_manager.get_term("base_velocity").lost_time > timeout
