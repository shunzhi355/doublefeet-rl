"""Separate recovery research: allowed body-ground contacts, no mid-episode reset tricks."""

import math

import torch
from isaaclab.managers import ManagerTermBase


class ResetRecovery(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from tools.recovery_geometry import templates

        rows = templates()["templates"]
        self.angles = torch.tensor(
            [r["tilt_deg"] for r in rows], device=env.device, dtype=torch.float32
        )
        self.poses = torch.tensor(
            [[r["root_z_m"], *r["quat_xyzw"]] for r in rows], device=env.device, dtype=torch.float32
        )
        self.start_tilt = torch.zeros(env.num_envs, device=env.device)
        self.template_index = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def __call__(
        self, env, env_ids, tilt_range_deg=(0, 90), easy_probability=0.5, cycle_templates=False
    ):
        low, high = tilt_range_deg
        if not 0 <= low <= high <= 90 or not 0 <= easy_probability <= 1:
            raise ValueError("Bounded reset tilt and easy-start probability required")
        allowed = ((self.angles >= low) & (self.angles <= high)).nonzero().flatten()
        easy = ((self.angles >= low) & (self.angles <= min(20, high))).nonzero().flatten()
        if not len(allowed) or (easy_probability > 0 and not len(easy)):
            raise ValueError("No geometric reset templates in requested range")
        n = len(env_ids)
        chosen = allowed[torch.randint(len(allowed), (n,), device=env.device)]
        if cycle_templates:
            if easy_probability:
                raise ValueError("A coverage probe must not mix easy starts")
            chosen = allowed[torch.arange(n, device=env.device) % len(allowed)]
        if easy_probability:
            easier = easy[torch.randint(len(easy), (n,), device=env.device)]
            choose_easy = torch.rand(n, device=env.device) < easy_probability
            chosen = torch.where(choose_easy, easier, chosen)
        robot = env.scene["robot"]
        root = robot.data.default_root_state.torch[env_ids].clone()
        root[:, :3] = env.scene.env_origins[env_ids]
        root[:, 2] += self.poses[chosen, 0]
        # Random heading around world Z preserves geometric ground clearance.
        yaw = torch.empty(n, device=env.device).uniform_(-math.pi, math.pi) / 2
        s, c = yaw.sin(), yaw.cos()
        x, y, z, w = self.poses[chosen, 1:].unbind(-1)
        root[:, 3:7] = torch.stack((c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z), -1)
        root[:, 7:] = 0
        robot.write_root_pose_to_sim_index(root_pose=root[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim_index(root_velocity=root[:, 7:13], env_ids=env_ids)
        self.start_tilt[env_ids] = self.angles[chosen]
        self.template_index[env_ids] = chosen


def upright_score(env):
    vertical = -env.scene["robot"].data.projected_gravity_b.torch[:, 2]
    return ((vertical + 1) / 2).clamp(0, 1).square()


class ResetSettledRecovery(ManagerTermBase):
    """Stationary native-sim starts. Ground height and joint angles are not fabricated."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import hashlib
        import json
        from pathlib import Path

        from doublefeet_rl.parameters import JOINT_NAMES

        if not cfg.params["pose_file"] or not cfg.params["pose_sha256"]:
            raise ValueError("Supply a checked settled-pose artifact and its SHA256")
        path = Path(cfg.params["pose_file"])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != cfg.params["pose_sha256"]:
            raise ValueError("Settled initialization artifact SHA mismatch")
        data = json.loads(content)
        payload = Path(env.cfg.scene.robot.spawn.usd_path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != data["payload_sha256"]:
            raise ValueError("Settled poses are not for this exact payload asset")
        if data["joint_order"] != list(JOINT_NAMES) or len(data["states"]) < 4:
            raise ValueError("Unexpected settled-state contract")
        self.robot = env.scene["robot"]
        self.joint_ids, _ = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)
        self.poses = torch.tensor(
            [[s["position"][2], *s["quat_xyzw"]] for s in data["states"]],
            dtype=torch.float32,
            device=env.device,
        )
        self.q = torch.tensor(
            [s["joint_position"] for s in data["states"]], dtype=torch.float32, device=env.device
        )
        self.template_index = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.start_tilt = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self, env, env_ids, pose_file, pose_sha256, standing_probability=0.25, cycle_templates=False
    ):
        del pose_file, pose_sha256
        if not 0 <= standing_probability <= 0.5:
            raise ValueError("Bounded easy standing-start fraction required")
        n = len(env_ids)
        chosen = torch.randint(len(self.poses), (n,), device=env.device)
        if cycle_templates:
            if standing_probability:
                raise ValueError("Coverage probe must not mix standing starts")
            chosen = torch.arange(n, device=env.device) % len(self.poses)
        standing = torch.rand(n, device=env.device) < standing_probability
        q = self.q[chosen].clone()
        q[standing] = 0
        root = self.robot.data.default_root_state.torch[env_ids].clone()
        root[:, :3] = env.scene.env_origins[env_ids]
        root[:, 2] += self.poses[chosen, 0]
        root[standing, 2] = env.scene.env_origins[env_ids][standing, 2] + 0.18427281022505706
        root[:, 3:7] = self.poses[chosen, 1:]
        root[standing, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device)
        yaw = torch.empty(n, device=env.device).uniform_(-math.pi, math.pi) / 2
        s, c = yaw.sin(), yaw.cos()
        x, y, z, w = root[:, 3:7].unbind(-1)
        root[:, 3:7] = torch.stack((c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z), -1)
        root[:, 7:] = 0
        self.robot.write_root_pose_to_sim_index(root_pose=root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root[:, 7:13], env_ids=env_ids)
        self.robot.write_joint_state_to_sim_index(
            position=q, velocity=torch.zeros_like(q), joint_ids=self.joint_ids, env_ids=env_ids
        )
        self.template_index[env_ids] = torch.where(standing, -1, chosen)
        self.start_tilt[env_ids] = torch.where(standing, 0.0, 90.0)


def height_score(env, target=0.18127281022505706):
    height = env.scene["robot"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (height / target).clamp(0, 1) * upright_score(env)


def neutral_cost(env):
    q = env.scene["robot"].data.joint_pos.torch
    return q.square().mean(-1) * upright_score(env).square()


def stable_standing(env, foot_sensor_cfg, nonfoot_sensor_cfg):
    """Instantaneous gate. Acceptance must additionally require continuous 2s dwell."""
    robot = env.scene["robot"]
    forces = env.scene["contact_forces"].data.net_normal_forces_w.torch.norm(dim=-1)
    feet = forces[:, foot_sensor_cfg.body_ids]
    others = forces[:, nonfoot_sensor_cfg.body_ids]
    z = robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (
        (-robot.data.projected_gravity_b.torch[:, 2] > math.cos(math.radians(10)))
        & (z > 0.16)
        & (z < 0.22)
        & (feet > 0.5).all(-1)
        & (others < 1).all(-1)
        & (robot.data.root_link_lin_vel_b.torch.norm(dim=-1) < 0.03)
        & (robot.data.root_link_ang_vel_b.torch.norm(dim=-1) < 0.15)
        & (robot.data.joint_pos.torch.abs().amax(-1) < 0.20)
    ).float()


def impact_cost(env, threshold=40.0):
    force = env.scene["contact_forces"].data.net_normal_forces_w.torch.norm(dim=-1)
    return ((force - threshold).clamp_min(0) / threshold).square().sum(-1).clamp_max(20)


def dense_hold(env, foot_sensor_cfg, nonfoot_sensor_cfg):
    from doublefeet_rl.recovery_math import hold_score

    robot = env.scene["robot"]
    force = env.scene["contact_forces"].data.net_normal_forces_w.torch.norm(dim=-1)
    return hold_score(
        -robot.data.projected_gravity_b.torch[:, 2],
        robot.data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2],
        robot.data.root_link_lin_vel_b.torch,
        robot.data.root_link_ang_vel_b.torch,
        robot.data.joint_pos.torch,
        force[:, foot_sensor_cfg.body_ids],
        force[:, nonfoot_sensor_cfg.body_ids],
    )


def escaped_recovery_area(env):
    xyz = env.scene["robot"].data.root_link_pos_w.torch - env.scene.env_origins
    return (xyz[:, :2].norm(dim=-1) > 0.7) | (xyz[:, 2] > 0.35)
