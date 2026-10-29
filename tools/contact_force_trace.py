"""Opt-in500Hz contact-force diagnostic; no default evaluator or acceptance changes."""

import hashlib
import json
from pathlib import Path

import torch

from doublefeet_rl.force_schedule import FirstEpisodeForceHook, FirstEpisodePulses
from tools.probe_physics_impacts import PhysicsObserver


class ContactForceTrace:
    def __init__(self, env, mode):
        import warp as wp

        self.wp = wp
        self.env = env
        assert env.cfg.events.push_robot is None
        self.event_terms = {mode:list(names) for mode, names in env.event_manager.active_terms.items()}
        assert all('push_robot' not in names for names in self.event_terms.values())
        self.schedule = FirstEpisodePulses(env.num_envs, mode, env.device)
        self.observer = PhysicsObserver(env)
        self.hook = FirstEpisodeForceHook(env, self.schedule)
        self.observer.active = self.schedule.alive
        self.robot = self.observer.robot
        self.base = self.robot.body_names.index('base_link')
        self.start_counter = env._sim_step_counter
        self.original_write = env.scene.write_data_to_sim
        self.original_update = env.scene.update
        self.records = {key: [] for key in ('clock', 'requested_force', 'bound_base_force',
            'bound_other_force_max', 'bound_torque_max', 'poststep_wrench_max',
            'pulse_remaining', 'contact_total_force')}
        self.last_write, self.installed = None, False
        self.scheduling_rng_checks = 0

    def __enter__(self):
        self.hook.__enter__()
        self.env.scene.write_data_to_sim = self.write
        self.env.scene.update = self.update
        self.installed = True
        return self

    def before_step(self, step, active):
        check = step in (500, 1000)
        cpu = torch.get_rng_state().clone() if check else None
        cuda = torch.cuda.get_rng_state(self.env.device).clone() if check else None
        self.schedule.before_step(step, active)
        if check:
            assert torch.equal(cpu, torch.get_rng_state())
            assert torch.equal(cuda, torch.cuda.get_rng_state(self.env.device))
            self.scheduling_rng_checks += 1

    def write(self, *args, **kwargs):
        before = self.hook.counter
        result = self.hook.write(*args, **kwargs)
        if self.hook.counter != before:
            bound = self.wp.to_torch(self.robot.data._sim_bind_body_external_wrench)
            other = [i for i in range(len(self.robot.body_names)) if i != self.base]
            self.last_write = dict(clock=self.hook.counter,
                requested_force=self.schedule.pulse.last_force.clone(),
                bound_base_force=bound[:, self.base, :3].clone(),
                bound_other_force_max=bound[:, other, :3].abs().amax((1, 2)),
                bound_torque_max=bound[:, :, 3:].abs().amax((1, 2)),
                pulse_remaining=self.schedule.pulse.remaining.clone())
            assert not self.robot.instantaneous_wrench_composer.active
        return result

    def update(self, dt):
        previous = self.observer.counter
        result = self.observer.update(dt)
        if previous == self.observer.counter:
            return result
        assert self.last_write is not None and self.last_write['clock'] == self.observer.counter
        for name in ('clock', 'requested_force', 'bound_base_force', 'bound_other_force_max',
                     'bound_torque_max', 'pulse_remaining'):
            self.records[name].append(self.last_write[name])
        bound = self.wp.to_torch(self.robot.data._sim_bind_body_external_wrench)
        self.records['poststep_wrench_max'].append(bound.abs().amax((1, 2)))
        total = self.wp.to_torch(self.observer.sensor.contact_view.total_force)
        self.records['contact_total_force'].append(total.reshape(self.env.num_envs, -1, 3).sum(1))
        return result

    def export(self, path, status='completed'):
        import numpy as np

        path = Path(path)
        if path.suffix != '.npz' or path.exists():
            raise ValueError('Fresh explicit contact-force trace required')
        cpu, cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(self.env.device).clone()
        arrays = {name:torch.stack(values).cpu().numpy()
                  for name, values in self.observer.records.items()}
        arrays.update({name:(np.asarray(values, dtype=np.int64) if name == 'clock'
                             else torch.stack(values).cpu().numpy())
                       for name, values in self.records.items()})
        assert arrays['active'].shape == (len(arrays['clock']), self.env.num_envs)
        assert np.array_equal(arrays['clock'], self.start_counter+np.arange(1, len(arrays['clock'])+1))
        finite = all(np.isfinite(value).all() for value in arrays.values())
        source = Path(__file__).resolve().parents[1]
        sources = ('tools/contact_force_trace.py', 'tools/probe_physics_impacts.py',
            'src/doublefeet_rl/force_schedule.py', 'src/doublefeet_rl/force_hook.py',
            'src/doublefeet_rl/force_pulse.py')
        metadata = dict(status=status, mode=self.schedule.mode, physics_dt_s=.002, policy_dt_s=.02,
            num_envs=self.env.num_envs, start_counter=self.start_counter,
            body_names=self.robot.body_names, base_body_id=self.base,
            motor_effort_names=self.observer.motor.joint_names,
            joint_velocity_names=self.robot.joint_names, sensor_names=self.observer.sensor.sensor_names,
            events=self.schedule.events, resets=self.schedule.resets,
            sensor_history_timestamp_action_unchanged_checks=self.observer.read_only_checks,
            scheduling_cpu_and_cuda_rng_unchanged_checks=self.scheduling_rng_checks,
            source_sha256={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in sources},
            all_arrays_finite=finite, old_root_velocity_push_disabled=True,
            registered_event_terms=self.event_terms,
            includes_startup_and_first_failing_physics_step=True, first_episode_mask='active',
            accepted=False, hardware_qualified=False,
            scope='500Hz sampled net normal/contact force, modeled motor effort and actual joint velocity. '
                'Not calibrated servo ratings, continuous-time maxima or get-up. Ground-contact '
                'total-force sums are raw diagnostics, not a validated contact-momentum oracle.')
        arrays['metadata_utf8'] = np.frombuffer(json.dumps(metadata, sort_keys=True,
            allow_nan=False).encode('utf-8'), dtype=np.uint8)
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        assert torch.equal(cpu, torch.get_rng_state())
        assert torch.equal(cuda, torch.cuda.get_rng_state(self.env.device))
        impulse = (arrays['requested_force']*arrays['active'][:, :, None]).astype(np.float64).sum(0)*.002
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size, status=status, mode=self.schedule.mode,
            samples=len(arrays['clock']), physics_dt_s=.002, all_arrays_finite=finite,
            scheduling_rng_checks=self.scheduling_rng_checks,
            first_episode_physics_samples_per_world=arrays['active'].sum(0).tolist(),
            first_episode_applied_impulse_N_s=impulse.tolist(),
            accepted=False, hardware_qualified=False)

    def close(self):
        if not self.installed:
            return
        assert self.env.scene.write_data_to_sim == self.write and self.env.scene.update == self.update
        self.env.scene.write_data_to_sim = self.hook.write
        self.env.scene.update = self.original_update
        self.hook.__exit__(None, None, None)
        self.installed = False
