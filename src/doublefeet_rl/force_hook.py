"""Explicit diagnostic-only native physics/reset adapter; no default task installation."""

import math

import torch

from doublefeet_rl.force_pulse import WorldComForceWriter


class PhysicsForcePulseHook:
    """Write before native scene submission; cancel selected pulses before native reset.

    The pinned ManagerBasedRLEnv increments its counter before scene submission,
    once per2ms step. Reset-related submissions at the current counter do not
    consume another pulse tick. Use only as an explicit context manager.
    """

    def __init__(self, env, pulse):
        if (env._physics_handles_decimation or env.cfg.decimation != 10
                or not math.isclose(env.physics_dt, .002, rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Pinned500Hz physics/50Hz policy without backend decimation required')
        if len(pulse.force) != env.num_envs or pulse.last_step is not None:
            raise ValueError('Fresh pulse controller matching the native world count required')
        self.env, self.pulse = env, pulse
        self.robot = env.scene['robot']
        self.writer = WorldComForceWriter(self.robot, pulse)
        self.counter = env._sim_step_counter
        self.original_write = env.scene.write_data_to_sim
        self.original_reset = env._reset_idx
        self.installed = False
        self.reset_calls = 0
        self.cancelled_active_pulses = torch.zeros_like(pulse.scheduled_count)

    def __enter__(self):
        if self.installed or self.pulse.last_step is not None:
            raise ValueError('Do not reuse an installed or consumed force hook')
        if self.robot.permanent_wrench_composer.active:
            raise ValueError('Unexpected permanent wrench provider')
        self.env.scene.write_data_to_sim = self.write
        self.env._reset_idx = self.reset
        self.installed = True
        return self

    def write(self, *args, **kwargs):
        counter = self.env._sim_step_counter
        if counter != self.counter:
            if counter != self.counter+1:
                raise ValueError('Missing native physics tick before force submission')
            if self.robot.permanent_wrench_composer.active:
                raise ValueError('Unexpected permanent wrench provider')
            self.writer.write(counter)
            self.counter = counter
        return self.original_write(*args, **kwargs)

    def reset(self, env_ids):
        # Native automatic resets provide int32 IDs; keep the original argument
        # for the SDK, using long IDs only for our owned bookkeeping tensors.
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.pulse.force.device)
        self.cancelled_active_pulses[ids] += (self.pulse.remaining[ids] > 0).long()
        self.pulse.reset(ids)
        self.reset_calls += 1
        return self.original_reset(env_ids)

    def __exit__(self, exc_type, exc_value, traceback):
        if (self.env.scene.write_data_to_sim != self.write
                or self.env._reset_idx != self.reset):
            raise ValueError('Another callback replaced the force hook during its lifetime')
        self.env.scene.write_data_to_sim = self.original_write
        self.env._reset_idx = self.original_reset
        self.installed = False
