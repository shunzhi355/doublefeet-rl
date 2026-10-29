"""Bounded interval-force controller and dense yaw cost; no SDK or hardware imports."""

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from doublefeet_rl.force_hook import PhysicsForcePulseHook
from doublefeet_rl.force_pulse import PlanarForcePulse


def normalized_yaw_cost(error, scale=.06, cap=25.):
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(cap) or cap <= 0:
        raise ValueError('Finite positive yaw scale/cap required')
    return (error/scale).square().clamp(max=cap)


class SubmittedForceHook(PhysicsForcePulseHook):
    def __init__(self, env, controller):
        super().__init__(env, controller.pulse)
        self.controller = controller

    def write(self, *args, **kwargs):
        previous = self.counter
        result = super().write(*args, **kwargs)
        if self.counter != previous:
            force = self.pulse.last_force
            self.controller.submitted_impulse += force*.002
            self.controller.submitted_ticks += force.abs().any(-1).long()
            self.controller.maximum_force = torch.maximum(
                self.controller.maximum_force, force.norm(dim=-1))
            self.controller.physics_ticks_since_install += 1
        return result

    def reset(self, env_ids):
        if self.controller.capture:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.pulse.force.device)
            self.controller.resets.append(dict(counter=self.env._sim_step_counter,
                env_ids=ids.cpu().tolist(), remaining_before=self.pulse.remaining[ids].cpu().tolist()))
        return super().reset(env_ids)


class BoundedForceController:
    def __init__(self, env, *, capture=False):
        self.env, self.capture = env, capture
        self.pulse = PlanarForcePulse(env.num_envs, env.device)
        self.scheduled = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.submitted_ticks = torch.zeros_like(self.scheduled)
        self.submitted_impulse = torch.zeros_like(self.pulse.force)
        self.maximum_force = torch.zeros(env.num_envs, device=env.device)
        self.hook = None
        self.events, self.resets = [], []
        self.physics_ticks_since_install = 0
        self.install_counter = None
        self.closed = False

    def schedule(self, env_ids, nominal, force_max=.5, duration_s=.1):
        if (type(force_max) not in (float, int) or not math.isfinite(force_max)
                or not 0 <= force_max <= .5 or duration_s != .1):
            raise ValueError('Bound force magnitude to0.5N and duration to100ms')
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.pulse.force.device)
        if (ids.ndim != 1 or len(ids.unique()) != len(ids)
                or ((ids < 0) | (ids >= len(self.pulse.force))).any()
                or nominal.shape != self.scheduled.shape or nominal.dtype != torch.bool
                or nominal.device != self.pulse.force.device or self.pulse.remaining[ids].any()):
            raise ValueError('Unique worlds without an overlapping pulse required')
        if self.closed:
            raise ValueError('Closed force controller')
        if self.hook is None:
            hook = SubmittedForceHook(self.env, self)
            hook.__enter__()
            self.hook = hook
            self.install_counter = self.env._sim_step_counter
        amplitude = torch.rand(len(ids), device=self.pulse.force.device)*force_max
        heading = torch.rand(len(ids), device=self.pulse.force.device)*(2*math.pi)
        force = torch.stack((amplitude*heading.cos(), amplitude*heading.sin(),
                             torch.zeros_like(amplitude)), -1)
        force[nominal[ids]] = 0.
        self.pulse.schedule(ids, force, duration_s)
        self.scheduled[ids] += force.abs().any(-1).long()
        if self.capture:
            self.events.append(dict(counter=self.env._sim_step_counter,
                first_physics_counter=self.env._sim_step_counter+1,
                env_ids=ids.cpu().tolist(), amplitude_N=amplitude.cpu().tolist(),
                heading_rad=heading.cpu().tolist(), nominal=nominal[ids].cpu().tolist(),
                force_N=force.cpu().tolist(), force_max_N=force_max, duration_s=duration_s))

    def reset(self, env_ids=None):
        self.pulse.reset(env_ids)

    def close(self):
        if self.closed:
            return
        if self.hook is not None and self.hook.installed:
            self.hook.__exit__(None, None, None)
        self.closed = True
        directory = getattr(self.env.cfg, 'force_receipt_directory', '')
        if directory:
            base = Path(__file__).resolve().parents[2]
            root = Path(directory).resolve()
            if not root.is_relative_to((base/'outputs').resolve()):
                raise ValueError('Force receipt directory must stay in this frozen worktree outputs')
            root.mkdir(parents=True, exist_ok=True)
            report = dict(process_id=os.getpid(), physics_dt_s=.002,
                install_counter=self.install_counter, final_counter=self.env._sim_step_counter,
                physics_ticks_since_install=self.physics_ticks_since_install,
                scheduled_pulses=self.scheduled.cpu().tolist(),
                submitted_force_ticks=self.submitted_ticks.cpu().tolist(),
                submitted_impulse_N_s=self.submitted_impulse.cpu().tolist(),
                maximum_submitted_force_N=self.maximum_force.cpu().tolist(),
                cancelled_active_pulses=(self.hook.cancelled_active_pulses.cpu().tolist()
                    if self.hook is not None else [0]*self.env.num_envs),
                callback_cleanup_restored=True, events=self.events, resets=self.resets,
                source_sha256={name:hashlib.sha256((base/name).read_bytes()).hexdigest()
                    for name in ('src/doublefeet_rl/real_force.py',
                                 'src/doublefeet_rl/force_hook.py', 'src/doublefeet_rl/force_pulse.py')},
                scope='Submitted instantaneous COM forces; this receipt is not a continuously '
                      'recorded backend trajectory or hardware measurement.',
                accepted=False, hardware_qualified=False)
            with (root/f'force_{os.getpid()}.json').open('x') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write('\n')
