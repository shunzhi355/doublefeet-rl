"""Opt-in robustness terms. No changes to old tasks, nominal limits or real hardware."""

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass

from doublefeet_rl.actuators.lx824 import LX824Actuator
from doublefeet_rl.robustness import (
    StepDelay,
    endpoint_lag_cohort,
    focused_delay_samples,
    friction_endpoint_samples,
    imu_action_lag_cohort,
    material_shape_groups,
    nominal_cohort,
    stratify_friction,
    upper_gyro_lag_cohort,
)
from doublefeet_rl.tasks.mdp.smooth_motion import (
    SmoothJointPositionAction,
    SmoothJointPositionActionCfg,
)


def _nominal(env):
    if not hasattr(env, "_robust_nominal_cohort"):
        env._robust_nominal_cohort = nominal_cohort(
            env.num_envs, getattr(env.cfg, "nominal_fraction", 0.), env.device
        )
    return env._robust_nominal_cohort


def _apply_lag_focus(env, buffer, env_ids, source):
    enabled = getattr(env.cfg, "imu_action_lag_focus", False)
    upper_only = getattr(env.cfg, "imu_action_lag_upper_only", False)
    endpoint_rehearsal = getattr(env.cfg, "endpoint_imu_action_lag_focus", False)
    gyro_only = getattr(env.cfg, "upper_gyro_lag_focus", False)
    gyro_half = getattr(env.cfg, "upper_gyro_lag_half_focus", False)
    gyro_three_quarter = getattr(env.cfg, "upper_gyro_lag_three_quarter_focus", False)
    if any(type(value) is not bool for value in (
            enabled, upper_only, endpoint_rehearsal, gyro_only, gyro_half, gyro_three_quarter)):
        raise ValueError("Joint-lag focus must be an explicit boolean")
    if gyro_half and gyro_three_quarter:
        raise ValueError("Fractional gyro focus modes are mutually exclusive")
    if gyro_half and not gyro_only:
        raise ValueError("Half upper gyro focus requires enabled gyro focus")
    if gyro_three_quarter and not gyro_only:
        raise ValueError("Three-quarter upper gyro focus requires enabled gyro focus")
    if gyro_only and not (enabled and upper_only and endpoint_rehearsal):
        raise ValueError("Upper gyro focus requires the complete endpoint-lag base curriculum")
    if endpoint_rehearsal and not (enabled and upper_only):
        raise ValueError("Endpoint lag rehearsal requires the reviewed upper-only base focus")
    if upper_only:
        if not enabled:
            raise ValueError("Upper-only selection requires enabled joint-lag focus")
        params = env.cfg.events.physics_material.params
        if (params.get("stratify_at") != .8
                or params.get("endpoint_focus") is not True
                or tuple(params.get("static_friction_range", ())) != (.65, 1.1)):
            raise ValueError("Upper-only lag requires the reviewed full-range endpoint bands")
    if not enabled:
        return
    if not hasattr(env, "_robust_imu_action_lag_cohort"):
        env._robust_imu_action_lag_cohort = imu_action_lag_cohort(_nominal(env), True, upper_only)
    effective_focus = env._robust_imu_action_lag_cohort
    if endpoint_rehearsal:
        if not hasattr(env, "_robust_endpoint_lag_cohort"):
            env._robust_endpoint_lag_cohort = endpoint_lag_cohort(_nominal(env), True)
        effective_focus = effective_focus | env._robust_endpoint_lag_cohort
    ids = buffer.indices if env_ids is None else buffer.indices[env_ids]
    original = buffer.delay[ids]
    # Opt-in audit state only, never an actor input or extra random draw.
    if not hasattr(buffer, "pre_focus_delay"):
        buffer.pre_focus_delay = buffer.delay.clone()
    buffer.pre_focus_delay[ids] = original
    buffer.delay[ids] = focused_delay_samples(
        original, ids, effective_focus, buffer.bounds, source
    )
    if gyro_only:
        if not hasattr(env, "_robust_upper_gyro_lag_cohort"):
            env._robust_upper_gyro_lag_cohort = upper_gyro_lag_cohort(
                _nominal(env), True, half=gyro_half, three_quarter=gyro_three_quarter
            )
        if source == "gyro":
            buffer.delay[ids] = focused_delay_samples(
                buffer.delay[ids], ids, env._robust_upper_gyro_lag_cohort, buffer.bounds, source
            )


class DelayedJointAction(SmoothJointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.transport = StepDelay(env.num_envs, 10, cfg.delay_steps, env.device)

    def process_actions(self, actions):
        super().process_actions(actions)
        delayed = self.transport.update(self.requested_targets, self._env.common_step_counter)
        self.requested_targets.copy_(delayed)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, "transport"):
            self.transport.reset(env_ids)
            _apply_lag_focus(self._env, self.transport, env_ids, "action")
            self.transport.delay[_nominal(self._env)] = 0


@configclass
class DelayedJointActionCfg(SmoothJointPositionActionCfg):
    class_type: type = DelayedJointAction
    delay_steps: tuple[int, int] = (0, 1)


class DelayedMeasurement(ManagerTermBase):
    SOURCES = {"gyro": mdp.imu_ang_vel, "gravity": mdp.pva_projected_gravity,
               "q": mdp.joint_pos_rel, "qd": mdp.joint_vel_rel}

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        name = cfg.params["source"]
        self.source_name = name
        self.source = self.SOURCES[name]
        self.buffer = StepDelay(env.num_envs, 3 if name in ("gyro", "gravity") else 10,
                                cfg.params["delay_steps"], env.device)

    def reset(self, env_ids=None):
        self.buffer.reset(env_ids)
        _apply_lag_focus(self._env, self.buffer, env_ids, self.source_name)
        self.buffer.delay[_nominal(self._env)] = 0

    def __call__(self, env, source, asset_cfg, delay_steps):
        return self.buffer.update(self.source(env, asset_cfg=asset_cfg), env.common_step_counter)


class RandomizeContactMaterial(ManagerTermBase):
    """Scoped workaround for interleaved static shapes in rc1 articulation material views.

    The stock material view writes a contiguous block; in the track scene that
    block includes arena shapes and misses seven Robot shapes. Use native labels
    to select the real Robot shapes, and notify the same solver change mechanism.
    One coefficient per robot/environment, with a lower fixed floor coefficient.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import warp as wp
        from isaaclab_newton.physics.newton_manager import NewtonManager
        from newton import ModelFlags

        if "newton" not in env.sim.physics_manager.__name__.lower():
            raise ValueError("Native shape-label material override requires Newton")
        self.manager = NewtonManager
        self.flags = ModelFlags.SHAPE_PROPERTIES
        model = self.manager.get_model()
        robots, floors = material_shape_groups(model.shape_label, env.num_envs)
        self.robots = torch.tensor(robots, device=env.device, dtype=torch.long)
        self.floors = torch.tensor(floors, device=env.device, dtype=torch.long)
        self.mu = wp.to_torch(model.shape_material_mu)
        self.restitution = wp.to_torch(model.shape_material_restitution)
        self.sampled_mu = torch.zeros(env.num_envs, device=env.device)
        self.lower_mu_cohort = None
        self.endpoint_mu_cohort = None
        self.pre_endpoint_mu = None

    def __call__(self, env, env_ids, static_friction_range, dynamic_friction_range,
                 restitution_range, num_buckets, asset_cfg, floor_mu=.2, stratify_at=None,
                 endpoint_focus=False):
        del dynamic_friction_range, num_buckets, asset_cfg
        low, high = static_friction_range
        if not 0 < floor_mu <= low <= high <= 2 or tuple(restitution_range) != (0., 0.):
            raise ValueError("Expected a lower floor mu and zero restitution")
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        samples = torch.empty(len(ids), device=env.device).uniform_(low, high)
        mapped, self.lower_mu_cohort = stratify_friction(
            samples, ids, _nominal(env), (low, high), stratify_at
        )
        pre_endpoint = mapped
        mapped, self.endpoint_mu_cohort = friction_endpoint_samples(
            mapped, ids, _nominal(env), self.lower_mu_cohort, (low, high), endpoint_focus
        )
        if endpoint_focus:
            if self.pre_endpoint_mu is None:
                self.pre_endpoint_mu = torch.zeros_like(self.sampled_mu)
            self.pre_endpoint_mu[ids] = pre_endpoint
            self.pre_endpoint_mu[_nominal(env)] = 1.
        self.sampled_mu[ids] = mapped
        self.sampled_mu[_nominal(env)] = 1.
        self.mu[self.robots[ids]] = self.sampled_mu[ids, None]
        self.restitution[self.robots[ids]] = 0
        self.mu[self.floors] = floor_mu
        self.restitution[self.floors] = 0
        self.manager.add_model_change(self.flags)


class RandomizePayloadMass(ManagerTermBase):
    """Vary the central point payload only; nominal training cohort remains exactly +1kg."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.base_id = self.robot.body_names.index("base_link")
        self.default_mass = None

    def __call__(self, env, env_ids, asset_cfg, mass_distribution_params, operation,
                 recompute_inertia):
        low, high = mass_distribution_params
        if operation != "add" or recompute_inertia or not -.2 <= low <= high <= .2:
            raise ValueError("Only bounded central point-payload deltas are supported")
        if self.default_mass is None:
            self.default_mass = self.robot.data.body_mass.torch[:, self.base_id].clone()
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        delta = torch.empty(len(ids), device=env.device).uniform_(low, high)
        delta[_nominal(env)[ids]] = 0.
        self.robot.set_masses_index(
            masses=(self.default_mass[ids] + delta)[:, None],
            body_ids=torch.tensor([self.base_id], device=env.device, dtype=torch.int32),
            env_ids=ids.to(torch.int32),
        )


class RandomizeServos(ManagerTermBase):
    """Our LX824 model is NOT IdealPDActuator: upstream gain randomizer skips it."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motor = env.scene["robot"].actuators["motors"]
        if not isinstance(self.motor, LX824Actuator):
            raise TypeError("This randomizer requires the explicit LX824 model")
        self.defaults = {name: getattr(self.motor, name).clone() for name in (
            "stiffness", "damping", "motor_effort_limit", "motor_velocity_limit")}

    def __call__(self, env, env_ids, kp_range, kd_range, strength_range, speed_range):
        ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids)
        for name, bounds in zip(self.defaults, (kp_range, kd_range, strength_range, speed_range),
                                strict=True):
            low, high = bounds
            if not 0 < low <= high or (name.startswith("motor_") and high > 1):
                raise ValueError("Positive gain scales required; never increase motor ratings")
            baseline = self.defaults[name][ids]
            factors = torch.empty_like(baseline).uniform_(low, high)
            factors[_nominal(env)[ids]] = 1.
            getattr(self.motor, name)[ids] = baseline * factors


class VelocityImpulse(ManagerTermBase):
    """Add a bounded planar delta-v, not a sustained force or a root teleport.

    Native root-velocity writer and its timing are shared with upstream push terms.
    Push count and delta-v are retained for evaluation provenance.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_step = torch.full_like(self.count, -1)
        self.last_delta = torch.zeros(env.num_envs, 6, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.count[ids] = 0
        self.last_step[ids] = -1
        self.last_delta[ids] = 0

    def __call__(self, env, env_ids, x, y, yaw=0.0):
        if not 0 <= x <= 0.2 or not 0 <= y <= 0.2 or not 0 <= yaw <= 0.5:
            raise ValueError("Impulse exceeds the bounded experimental envelope")
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        robot = env.scene["robot"]
        before = robot.data.root_vel_w.torch[env_ids].clone()
        delta = torch.zeros_like(before)
        for index, limit in ((0, x), (1, y), (5, yaw)):
            delta[:, index].uniform_(-limit, limit)
        delta[_nominal(env)[env_ids]] = 0.
        robot.write_root_velocity_to_sim_index(root_velocity=before + delta, env_ids=env_ids)
        self.count[env_ids] += 1
        self.last_step[env_ids] = env.common_step_counter
        self.last_delta[env_ids] = delta
