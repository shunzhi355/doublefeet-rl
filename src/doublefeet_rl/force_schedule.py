"""Deterministic exposed diagnostic schedule; no task registration or PPO integration."""

import torch

from doublefeet_rl.force_hook import PhysicsForcePulseHook
from doublefeet_rl.force_pulse import PlanarForcePulse


class FirstEpisodePulses:
    """Two100ms pulses at10s/20s; first-episode death is irreversible."""

    def __init__(self, num_envs, mode, device='cpu'):
        if mode not in ('off', 'on') or type(num_envs) is not int or not 1 <= num_envs <= 16:
            raise ValueError('Explicit off/on mode and1..16 worlds required')
        self.mode = mode
        self.pulse = PlanarForcePulse(num_envs, device)
        pattern = torch.tensor([[.5, 0, 0], [-.5, 0, 0], [0, .5, 0], [0, -.5, 0],
            [.3, .4, 0], [.3, -.4, 0], [-.3, .4, 0], [0, 0, 0]], device=device)
        self.directions = pattern[torch.arange(num_envs, device=device) % 8]
        self.alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_policy_step = -1
        self.events, self.resets = [], []

    def before_step(self, step, active):
        if type(step) is not int or step != self.last_policy_step+1 or not 0 <= step < 1500:
            raise ValueError('Consecutive policy ticks within the30s50Hz diagnostic required')
        if active.shape != self.alive.shape or active.dtype != torch.bool or active.device != self.alive.device:
            raise ValueError('Matching boolean first-episode mask required')
        lost = (self.alive & ~active).nonzero().flatten()
        self.pulse.reset(lost)
        self.alive &= active
        self.last_policy_step = step
        if step in (500, 1000):
            ids = self.alive.nonzero().flatten()
            forces = self.directions[ids] if self.mode == 'on' else torch.zeros_like(self.directions[ids])
            self.pulse.schedule(ids, forces, .1)
            self.events.append(dict(policy_step=step, time_s=step*.02,
                env_ids=ids.cpu().tolist(), forces_N=forces.cpu().tolist(), duration_s=.1))

    def mark_reset(self, env_ids, physics_counter):
        """Called before native reset; the audited parent hook cancels the bank."""
        self.resets.append(dict(physics_counter=physics_counter, env_ids=env_ids.cpu().tolist(),
            remaining_before=self.pulse.remaining[env_ids].cpu().tolist(),
            first_episode_before=self.alive[env_ids].cpu().tolist()))
        self.alive[env_ids] = False


class FirstEpisodeForceHook(PhysicsForcePulseHook):
    def __init__(self, env, schedule):
        super().__init__(env, schedule.pulse)
        self.schedule = schedule

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.pulse.force.device)
        self.schedule.mark_reset(ids, self.env._sim_step_counter)
        return super().reset(env_ids)
