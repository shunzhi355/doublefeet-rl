"""Bounded planar forces on a500Hz physics clock, for explicit future diagnostics.

This module is not installed in existing tasks. It uses the instantaneous COM
wrench interface verified by78r2, never a root-pose/velocity writer.
"""

import math

import torch


class PlanarForcePulse:
    """Independent per-world pulses; repeated reads of a physics tick are idempotent."""

    def __init__(self, num_envs, device='cpu'):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError('Positive integer world count required')
        self.dt = .002
        self.force = torch.zeros(num_envs, 3, device=device)
        self.remaining = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_force = torch.zeros_like(self.force)
        self.impulse = torch.zeros_like(self.force)
        self.applied_ticks = torch.zeros_like(self.remaining)
        self.scheduled_count = torch.zeros_like(self.remaining)
        self.last_step = None

    def schedule(self, env_ids, forces, duration_s=.1):
        if (isinstance(duration_s, bool) or not isinstance(duration_s, (int, float))
                or not math.isfinite(duration_s) or not 0 < duration_s <= .1):
            raise ValueError('Pulse duration must be in(0,.1] seconds')
        ticks = duration_s/self.dt
        if not math.isclose(ticks, round(ticks), abs_tol=1e-9, rel_tol=0):
            raise ValueError('Pulse duration must contain whole2ms physics ticks')
        if (env_ids.ndim != 1 or env_ids.dtype != torch.long
                or env_ids.device != self.force.device
                or len(env_ids.unique()) != len(env_ids)
                or ((env_ids < 0) | (env_ids >= len(self.force))).any()):
            raise ValueError('Unique valid world IDs on the force device required')
        if (forces.shape != (len(env_ids), 3) or forces.device != self.force.device
                or forces.dtype != self.force.dtype or not torch.isfinite(forces).all()
                or forces[:, 2].any() or (forces.norm(dim=-1) > .5+1e-7).any()):
            raise ValueError('Finite planar float32 forces with magnitude <=0.5N required')
        if self.remaining[env_ids].any():
            raise ValueError('Do not overwrite an active pulse')
        nonzero = forces.abs().any(-1)
        self.force[env_ids] = forces
        self.remaining[env_ids] = nonzero.long()*round(ticks)
        self.scheduled_count[env_ids] += nonzero.long()

    def advance(self, step):
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError('Nonnegative integer physics clock required')
        if self.last_step == step:
            return self.last_force.clone()
        if self.last_step is not None and step != self.last_step+1:
            raise ValueError('Physics clock must advance exactly one tick')
        active = self.remaining > 0
        self.last_force.copy_(torch.where(active[:, None], self.force, 0.))
        self.remaining -= active.long()
        self.force[self.remaining == 0] = 0.
        self.impulse += self.last_force*self.dt
        self.applied_ticks += active.long()
        self.last_step = step
        return self.last_force.clone()

    def reset(self, env_ids=None):
        """Cancel selected worlds; the environment's global physics clock keeps advancing."""
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.force, self.remaining, self.last_force, self.impulse,
                      self.applied_ticks, self.scheduled_count):
            value[ids] = 0


class WorldComForceWriter:
    """Call once before scene.write_data_to_sim, using the real500Hz env counter.

    The caller must cancel pulse state when an episode resets. OFF writes rely
    on the native automatic clearing proved in78r2; no persistent composer is used.
    """

    def __init__(self, robot, pulse):
        self.robot, self.pulse = robot, pulse
        self.base = robot.body_names.index('base_link')
        self.last_submitted_step = None
        self._force_payload = None
        self._torque_payload = None

    def write(self, step):
        if step == self.last_submitted_step:
            return self.pulse.last_force.clone()
        force = self.pulse.advance(step)
        if force.any():
            composer = self.robot.instantaneous_wrench_composer
            if composer.active:
                raise ValueError('Unexpected existing instantaneous wrench provider')
            # Keep Torch inputs alive through native asynchronous submission.
            self._force_payload = force[:, None]
            self._torque_payload = torch.zeros_like(self._force_payload)
            composer.set_forces_and_torques_index(
                forces=self._force_payload, torques=self._torque_payload,
                body_ids=[self.base], is_global=True)
        self.last_submitted_step = step
        return force
