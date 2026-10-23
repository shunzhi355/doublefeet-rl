"""Camera-commanded locomotion. Ground-truth track state is reward/metric only."""

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from doublefeet_rl.arena import SPEC
from doublefeet_rl.navigation import sample_centerline, track_projection
from doublefeet_rl.vision import LineTracker, steering_from_image


class CameraVelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.tracker = LineTracker(self.num_envs, self.device)
        self.near = torch.zeros(self.num_envs, device=self.device)
        self.far = torch.zeros_like(self.near)
        self.confidence = torch.zeros_like(self.near)
        self.lost_time = torch.zeros_like(self.near)
        self.age = torch.zeros_like(self.near)
        self.need_image = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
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

    def _update_command(self):
        # Camera captures at 25 Hz, policy acts at 50 Hz. No map pose is read here.
        if self._env.common_step_counter % 2 == 0 or self.need_image.any():
            image = self._env.scene["line_camera"].data.output["rgb"].torch
            near, far, confidence, _, _ = self.tracker.detect(image)
            self.near.copy_(near)
            self.far.copy_(far)
            self.confidence.copy_(confidence)
            self.need_image[:] = False
        dt = self._env.step_dt
        valid = self.confidence >= 2.0 / 3.0 - 1e-5
        self.lost_time[:] = torch.where(valid, 0.0, self.lost_time + dt)
        self.age += dt
        speed = self.cfg.target_speed * (self.age / self.cfg.ramp_time_s).clamp(0, 1)
        speed = torch.where(valid, speed, 0.0)
        yaw = steering_from_image(self.near, self.far, self.cfg.yaw_limit)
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
