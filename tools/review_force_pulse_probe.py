"""Independent NumPy waveform/ledger/Fdt/reset replay; no force-controller imports."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def review(run, source_commit):
    run = Path(run)
    m = json.loads((run/'manifest.json').read_text())
    assert m['source_commit'] == source_commit and m['status'] == 'awaiting_analysis'
    assert m['no_learning'] and m['no_policy_loaded'] and not m['accepted']
    assert all(sha(run/'frozen'/name) == digest for name, digest in m['source_hashes'].items())
    assert sha(run/'native_tests.log') == m['native_tests_sha256']
    assert '1097 passed, 52 warnings' in (run/'native_tests.log').read_text()
    assert sha(run/'force78r2_review.json') == m['prior_force78r2_review_sha256'] == (
        'c1162b1a27e27fc25e0a5de66fbce00b330edeb45a0872f9a5cf187e3745070e')
    assert len(m['runtime_source_hashes']) == 6
    assert all(sha(run/'runtime_sources'/name) == digest
               for name, digest in m['runtime_source_hashes'].items())
    p = json.loads((run/'probe.json').read_text())
    assert sha(run/'probe.json') == m['report_sha256']
    assert p['accepted_preflight'] and p['pulse_controller'] and p['status'] == 'completed'
    assert p['no_learning'] and p['no_policy_loaded'] and p['no_reset_during_measurement']
    assert p['completed_steps'] == 175 and p['physics_dt_s'] == .002
    assert p['nominal_fraction'] == .25 and p['base_body_id'] == 0
    assert p['source_sha256'] == sha(run/'frozen/tools/probe_external_wrench.py')
    for key, name in (('pulse_source_sha256', 'force_pulse.py'),
                      ('hook_source_sha256', 'force_hook.py')):
        assert p[key] == sha(run/'frozen/src/doublefeet_rl'/name)
    assert sha(run/'probe.npz') == m['raw_trace']['sha256'] == p['raw_trace']['sha256']
    with np.load(run/'probe.npz', allow_pickle=False) as stream:
        raw = {key:stream[key] for key in stream.files}
    assert all(np.isfinite(value).all() for value in raw.values())
    force = np.array([[.5, 0, 0], [-.5, 0, 0], [0, .5, 0], [0, -.5, 0],
        [.3, .4, 0], [.3, -.4, 0], [-.3, .4, 0], [0, 0, 0]], dtype=np.float32)
    expected = np.zeros((175, 8, 3), dtype=np.float32)
    expected[25:75] = force
    expected[50:75, [0, 2]] = 0
    expected[125] = force
    np.testing.assert_array_equal(raw['expected_force'], expected)
    np.testing.assert_array_equal(raw['physics_counter'],
        p['initial_physics_counter']+np.arange(1, 176))
    remaining, applied, scheduled = (np.zeros(8, dtype=np.int64) for _ in range(3))
    impulse = np.zeros((8, 3), dtype=np.float32)
    nonzero = np.any(force != 0, axis=1)
    for tick in range(175):
        if tick in (25, 125):
            remaining[:] = nonzero*(50 if tick == 25 else 1)
            scheduled += nonzero
        if tick == 50:
            for value in (remaining, applied, scheduled, impulse):
                value[[0, 2]] = 0
        active = remaining > 0
        np.testing.assert_array_equal(expected[tick], force*active[:, None])
        remaining -= active
        applied += active
        impulse += expected[tick]*np.float32(.002)
        for name, value in (('pulse_remaining', remaining), ('pulse_applied_ticks', applied),
                            ('pulse_scheduled_count', scheduled)):
            np.testing.assert_array_equal(raw[name][tick], value)
        np.testing.assert_allclose(raw['pulse_impulse'][tick], impulse, rtol=0, atol=2e-8)
    before, after = raw['bound_wrench_before_step'], raw['bound_wrench_after_step']
    assert before.shape == after.shape == (175, 8, 11, 6)
    np.testing.assert_allclose(before[:, :, 0, :3], expected, rtol=0, atol=2e-6)
    assert not before[:, :, 1:].any() and not before[:, :, :, 3:].any()
    assert not after.any() and not raw['composer_active_after_write'].any()
    assert not raw['state0_force_max'].any() and not raw['state1_force_max'].any()
    assert not raw['contact_force'].any() and raw['height'].min() > 4.
    np.testing.assert_allclose(p['initial_root_quat_xyzw'],
        np.tile([0, 0, np.sin(.35), np.cos(.35)], (8, 1)), rtol=0, atol=1e-6)
    mass, velocity = raw['body_mass'], raw['com_velocity'].astype(np.float64)
    assert mass.shape == (8, 11) and velocity.shape == (176, 8, 11, 3)
    np.testing.assert_array_equal(mass, p['body_mass_kg'])
    gravity = mass.sum(1)[:, None]*np.array([0., 0., -9.81])[None]
    momentum = (velocity*mass[None, :, :, None]).sum(2)
    dp = (expected.astype(np.float64)+gravity[None])*.002
    residual = np.diff(momentum, axis=0)-dp
    cumulative = momentum[1:]-momentum[0]-np.cumsum(dp, axis=0)
    assert np.abs(residual).max() < 5e-5 and np.abs(cumulative).max() < 1e-4
    external = momentum[-1]-momentum[0]-gravity*.35
    target = expected.astype(np.float64).sum(0)*.002
    np.testing.assert_allclose(external, target, rtol=0, atol=1e-4)
    np.testing.assert_allclose(p['actual_external_impulse_N_s'], external, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p['expected_external_impulse_N_s'], target, rtol=0, atol=3e-8)
    a = p['reset_cancellation_audit']
    assert a['selected_ids'] == [0, 2] and a['native_id_dtype'] == 'torch.int32'
    assert a['physics_counter_before'] == a['physics_counter_after'] == raw['physics_counter'][-1]+1
    assert a['remaining_before'] == [49, 49, 49, 49, 49, 49, 49, 0]
    assert a['remaining_after'] == [0, 49, 0, 49, 49, 49, 49, 0]
    assert a['following_tick_remaining'] == [0, 48, 0, 48, 48, 48, 48, 0]
    assert a['cancelled_active_pulses'] == [1, 0, 1, 0, 0, 0, 0, 0] and a['reset_calls'] == 1
    assert a['untouched_ids'] == [1, 3, 4, 5, 6, 7] and a['untouched_world_state_exact']
    assert len(a['untouched_state_before']) == len(a['untouched_state_after']) == 5
    for old, new in zip(a['untouched_state_before'], a['untouched_state_after'], strict=True):
        np.testing.assert_array_equal(old, new)
    for name, vector in (('preceding_tick_bound_wrench', force),
                         ('following_tick_bound_wrench', force*np.array([0, 1, 0, 1, 1, 1, 1, 1])[:, None])):
        wrench = np.asarray(a[name])
        assert wrench.shape == (8, 11, 6)
        np.testing.assert_allclose(wrench[:, 0, :3], vector, rtol=0, atol=2e-6)
        assert not wrench[:, 1:].any() and not wrench[:, :, 3:].any()
    assert a['following_tick_poststep_force_zero']
    return dict(status='all175_force_ticks_ledger_momentum_and_separate_native_reset_replayed',
        manifest_sha256=sha(run/'manifest.json'), report_sha256=sha(run/'probe.json'),
        raw_trace_sha256=sha(run/'probe.npz'), source_commit=source_commit,
        source_files_verified=len(m['source_hashes']), runtime_source_hashes=m['runtime_source_hashes'],
        all8_robot11_body_com_momenta_recomputed=True, selected_reset_cancellation_replayed=True,
        off_clearing_and_both_native_states_zero=True, all175_pulse_ledger_rows_replayed=True,
        maximum_step_momentum_residual_N_s=float(np.abs(residual).max()),
        maximum_cumulative_momentum_residual_N_s=float(np.abs(cumulative).max()),
        maximum_force_binding_error_N=float(np.abs(before[:, :, 0, :3]-expected).max()),
        expected_external_impulse_N_s=target.tolist(), actual_external_impulse_N_s=external.tolist(),
        analysis_source_sha256=sha(__file__), accepted_preflight=True, no_learning=True,
        accepted=False, hardware_qualified=False, recovery_enabled=False,
        scope='Planar free-flight controller/reset mechanism only, not contact walking or trained robustness.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--write-and-archive', action='store_true')
    args = parser.parse_args()
    result = review(args.run, args.source_commit)
    if args.write_and_archive:
        with (args.run/'independent_review.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        shutil.copy2(__file__, args.run/'independent_review_source.py')
        frozen = args.run/'frozen'
        archive_root = args.run.resolve().parent.parent
        assert args.run.resolve().parent == archive_root/'outputs'
        assert sha(archive_root/'tools/archive_experiment.py') == sha(frozen/'tools/archive_experiment.py')
        receipt = json.loads(subprocess.check_output([sys.executable, '-m', 'tools.archive_experiment',
            '--run', str(args.run)], cwd=archive_root, text=True,
            env=dict(os.environ, PYTHONPATH=str(archive_root/'src')+os.pathsep+str(archive_root))))
        receipt.update(manifest_sha256=result['manifest_sha256'],
            review_sha256=sha(args.run/'independent_review.json'), accepted_preflight=True)
        print(json.dumps(receipt), flush=True)
    else:
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
