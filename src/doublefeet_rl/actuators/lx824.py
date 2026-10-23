"""Explicit LX-824 PD actuator for the Isaac Lab 3.0.0rc1 actuator API."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
from isaaclab.actuators.actuator_base import resolve_joint_parameter
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from doublefeet_rl.control import (
    DEFAULT_KD,
    DEFAULT_KP,
    LX824_NO_LOAD_SPEED_RAD_S,
    LX824_STALL_TORQUE_NM,
    motor_pd_effort,
)


class LX824Actuator(ActuatorBase):
    """Convert motor position targets into explicit output-shaft efforts.

    Supply ``ArticulationActions.joint_positions`` in radians. Desired velocity
    is zero; velocity and feed-forward effort commands are not used. ``compute``
    replaces commands with joint efforts and clears position/velocity commands.
    ``computed_effort`` records raw PD demand; ``applied_effort`` and
    ``motor_effort`` record the effort after the torque-speed envelope.
    """

    cfg: LX824ActuatorCfg

    def __init__(
        self,
        cfg: LX824ActuatorCfg,
        joint_names: list[str],
        joint_ids: slice | torch.Tensor,
        num_envs: int,
        device: str,
        stiffness: torch.Tensor | float = 0.0,
        damping: torch.Tensor | float = 0.0,
        actuator_effort_limit: torch.Tensor | float | None = None,
        actuator_velocity_limit: torch.Tensor | float | None = None,
    ):
        # Isaac Lab 3.0.0rc1: the base constructor takes limits, not PD gains.
        super().__init__(
            cfg,
            joint_names,
            joint_ids,
            num_envs,
            device,
            actuator_effort_limit,
            actuator_velocity_limit,
        )
        self.stiffness = self._resolve(cfg.stiffness, stiffness, joint_names)
        self.damping = self._resolve(cfg.damping, damping, joint_names)
        self.motor_effort_limit = self._resolve(
            cfg.motor_effort_limit, LX824_STALL_TORQUE_NM, joint_names
        )
        self.motor_velocity_limit = self._resolve(
            cfg.motor_velocity_limit, LX824_NO_LOAD_SPEED_RAD_S, joint_names
        )
        self.motor_effort = torch.zeros(num_envs, self.num_joints, device=device)

    def _resolve(self, cfg_value, default, joint_names):
        return resolve_joint_parameter(
            cfg_value, default, joint_names, self._num_envs, self._device
        )

    def reset(self, env_ids: Sequence[int] | None = None):
        """No controller history needs resetting for this stateless PD model."""
        pass

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        target = control_action.joint_positions
        if target is None:
            raise ValueError("LX824Actuator requires joint_positions targets.")
        self.computed_effort = self.stiffness * (target - joint_pos) - self.damping * joint_vel
        effort = motor_pd_effort(
            target,
            joint_pos,
            joint_vel,
            self.stiffness,
            self.damping,
            self.motor_effort_limit,
            self.motor_velocity_limit,
        )
        self.applied_effort = effort
        self.motor_effort = effort
        control_action.joint_efforts = effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class LX824ActuatorCfg(ActuatorBaseCfg):
    """Configurable PD gains and approximate LX-824 output-shaft limits.

    ``stiffness=8.0`` and ``damping=0.15`` are conservative initial training
    parameters, not measured servo gains. Gains and motor limits accept scalar
    values or Isaac Lab joint-name/regex dictionaries. The linear envelope is
    not a measured response or a continuous-duty torque rating.
    """

    class_type: type = LX824Actuator
    stiffness: dict[str, float] | float = DEFAULT_KP
    damping: dict[str, float] | float = DEFAULT_KD
    motor_effort_limit: dict[str, float] | float = LX824_STALL_TORQUE_NM
    """Output-shaft stall torque in N m."""
    motor_velocity_limit: dict[str, float] | float = LX824_NO_LOAD_SPEED_RAD_S
    """Output-shaft no-load velocity in rad/s."""
