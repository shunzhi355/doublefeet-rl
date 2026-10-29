"""Independent NumPy ground-contact waveform/mask/binding and original-gate replay."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys

import numpy as np

from tools.audit_feedback_timing import compare_initial
from tools.contact_force_cases import contact_force_cases
from tools.refine_payload import assess
from tools.review_motion_scores import compare_metrics, load_trace, recompute
from tools.train_payload import sha


def review_force(path, report, motion, mode, frozen):
    with np.load(path, allow_pickle=False) as stream:
        meta = json.loads(stream['metadata_utf8'].tobytes())
        raw = {k:stream[k].copy() for k in stream.files if k != 'metadata_utf8'}
    assert meta['status'] == 'completed' and meta['mode'] == mode
    assert meta['physics_dt_s'] == .002 and meta['policy_dt_s'] == .02 and meta['num_envs'] == 16
    assert meta['old_root_velocity_push_disabled'] and meta['all_arrays_finite']
    assert all('push_robot' not in names for names in meta['registered_event_terms'].values())
    assert meta['includes_startup_and_first_failing_physics_step']
    assert all(sha(frozen/name) == digest for name, digest in meta['source_sha256'].items())
    assert all(np.isfinite(value).all() for value in raw.values())
    count, n = raw['active'].shape
    assert n == 16 and raw['active'].dtype == np.bool_
    assert count == len(motion['first_active'])*10 and 0 < count <= 15000
    np.testing.assert_array_equal(raw['clock'], meta['start_counter']+np.arange(1, count+1))
    times = (np.arange(count)+1)*.002
    ends = np.asarray(report['first_episode_seconds'])
    alive = times[:, None] <= ends[None]+1e-6
    np.testing.assert_array_equal(raw['active'], alive)
    assert meta['sensor_history_timestamp_action_unchanged_checks'] == count//10
    pattern = np.array([[.5, 0, 0], [-.5, 0, 0], [0, .5, 0], [0, -.5, 0],
        [.3, .4, 0], [.3, -.4, 0], [-.3, .4, 0], [0, 0, 0]]*2, dtype=np.float32)
    expected = np.zeros((count, 16, 3), dtype=np.float32)
    remaining = np.zeros((count, 16), dtype=np.int64)
    event_steps = [step for step in (500, 1000) if step*10 < count]
    assert meta['scheduling_cpu_and_cuda_rng_unchanged_checks'] == len(event_steps)
    assert len(meta['events']) == len(event_steps)
    for event, step in zip(meta['events'], event_steps, strict=True):
        assert event['policy_step'] == step and event['time_s'] == step*.02 and event['duration_s'] == .1
        ids = np.flatnonzero(ends > step*.02+1e-6)
        assert event['env_ids'] == ids.tolist()
        vectors = pattern[ids] if mode == 'on' else np.zeros((len(ids), 3), dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(event['forces_N'], dtype=np.float32).reshape(-1, 3), vectors)
        if mode == 'on':
            start, stop = step*10, min(step*10+50, count)
            expected[start:stop] = pattern[None]*alive[start:stop, :, None]
            values = (49-np.arange(stop-start))[:, None]*alive[start:stop]
            remaining[start:stop] = values*np.any(pattern != 0, axis=1)[None]
    np.testing.assert_array_equal(raw['requested_force'], expected)
    np.testing.assert_array_equal(raw['pulse_remaining'], remaining)
    np.testing.assert_allclose(raw['bound_base_force'], expected, rtol=0, atol=2e-6)
    assert not raw['bound_other_force_max'].any() and not raw['bound_torque_max'].any()
    assert not raw['poststep_wrench_max'].any()
    for key in ('normal_force', 'joint_velocity', 'motor_effort', 'contact_total_force'):
        assert raw[key].shape[:2] == alive.shape
    assert raw['normal_force'].shape[2] == len(meta['sensor_names'])
    assert raw['motor_effort'].shape[2] == len(meta['motor_effort_names']) == 10
    assert raw['joint_velocity'].shape[2] == len(meta['joint_velocity_names']) == 10
    assert raw['contact_total_force'].shape == (count, 16, 3)
    assert np.all(raw['normal_force'] >= 0)
    assert report['contact_force_diagnostic']['samples'] == count
    np.testing.assert_array_equal(report['contact_force_diagnostic']['first_episode_physics_samples_per_world'], alive.sum(0))
    impulse = expected.astype(np.float64).sum(0)*.002
    np.testing.assert_allclose(report['contact_force_diagnostic']['first_episode_applied_impulse_N_s'], impulse, rtol=0, atol=1e-12)
    seen = np.zeros(16, dtype=bool)
    for reset in meta['resets']:
        ids = np.asarray(reset['env_ids'], dtype=np.int64)
        assert len(ids) == len(np.unique(ids)) and np.all((0 <= ids) & (ids < 16))
        index = reset['physics_counter']-meta['start_counter']-1
        assert 0 <= index < count
        np.testing.assert_array_equal(reset['remaining_before'], remaining[index, ids])
        np.testing.assert_array_equal(reset['first_episode_before'], ~seen[ids])
        first = ids[~seen[ids]]
        np.testing.assert_allclose(ends[first], times[index], rtol=0, atol=2e-5)
        seen[ids] = True
    np.testing.assert_array_equal(seen, np.array([bool(v) for v in report['first_episode_failures']]))
    effort_limits = np.asarray(report['initial_domain']['actuator_parameters']['motor_effort_limit'])
    assert effort_limits.shape == (16, 10)
    violation = np.where(alive[:, :, None], np.abs(raw['motor_effort'])-effort_limits[None], -np.inf)
    assert violation.max() <= 1e-5
    forced = np.any(expected != 0, axis=-1)
    grounded = raw['normal_force'].sum(-1) > .5
    ground_force_samples = int((forced & grounded & alive).sum())
    if mode == 'on':
        assert ground_force_samples > 0
    return dict(samples=count, first_episode_samples=alive.sum(0).tolist(),
        impulse_N_s=impulse.tolist(), force_on_ground_samples=ground_force_samples,
        maximum_bound_force_error_N=float(np.abs(raw['bound_base_force']-expected).max()),
        maximum_first_episode_normal_force_N=float(raw['normal_force'][alive].max()),
        maximum_joint_velocity_rad_s=np.where(alive[:, :, None], np.abs(raw['joint_velocity']), 0).max((0, 1)).tolist(),
        maximum_modeled_motor_effort_Nm=np.where(alive[:, :, None], np.abs(raw['motor_effort']), 0).max((0, 1)).tolist(),
        full500Hz_waveform_mask_and_binding_recomputed=True,
        first_failure_included_and_reset_episodes_excluded=True, reset_events_replayed=len(meta['resets']))


def review(run, source_commit):
    run = Path(run)
    m = json.loads((run/'manifest.json').read_text())
    frozen = run/'frozen'
    assert m['status'] == 'awaiting_analysis' and m['source_commit'] == source_commit and m['no_learning']
    assert all(sha(frozen/name) == digest for name, digest in m['source_hashes'].items())
    assert sha(run/'native_tests.log') == m['native_tests_sha256']
    assert '1100 passed, 52 warnings' in (run/'native_tests.log').read_text()
    assert sha(run/'force80_review.json') == m['force80_review_sha256'] == 'bc10cfdbb8d533b4c4b7bf315a38394b5cda2f50b2f5c1c39148df497bb02619'
    assert all(sha(run/'runtime_sources'/name) == digest for name, digest in m['runtime_source_hashes'].items())
    assert m['parent_sha256'] == '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'
    local_checkpoint = frozen/'outputs/contact_force_inputs/parent68_actor270_critic47.pt'
    assert sha(local_checkpoint) == m['parent_sha256']
    assert sha(frozen/'outputs/contact_force_inputs/centered_full_box.usd') == m['usd_sha256']
    assert m['cases'] == contact_force_cases(PurePosixPath(m['checkpoint']).parent)
    assert len(m['cases']) == len(m['results']) == 8
    reports, reviewed, maximum = {}, [], 0.
    for case, result in zip(m['cases'], m['results'], strict=True):
        name = case['name']
        assert name == result['name']
        report = json.loads((run/(name+'.json')).read_text())
        assert sha(run/(name+'.json')) == result['report_sha256']
        assert sha(run/(name+'_motion.npz')) == result['motion_sha256']
        assert sha(run/(name+'_force.npz')) == result['force_sha256'] == report['contact_force_diagnostic']['sha256']
        expected = assess(case, report, m['checkpoint'])
        assert all(result[k] == value for k, value in expected.items())
        trace = load_trace(run/(name+'_motion.npz'), report)
        scores, error = recompute(case, report, trace)
        maximum = max(maximum, error, compare_metrics(scores, result['per_environment_raw_recomputation']))
        physical = review_force(run/(name+'_force.npz'), report, trace, case['mode'], frozen)
        reviewed.append(dict(name=name, mode=case['mode'], passed=result['passed'],
            attempts=result['attempts'], survivors=result['survivors'], physical=physical,
            report_sha256=result['report_sha256'], force_sha256=result['force_sha256'], per_environment=scores))
        reports[name] = report
        if case['mode'] == 'on':
            paired = compare_initial(reports[f"force_off_seed{case['seed']}"], report, {})
            assert paired == m['pairings'][str(case['seed'])] and all(paired.values())
    totals = {mode:{k:sum(r[k] for r in reviewed if r['mode'] == mode)
                   for k in ('passed', 'attempts', 'survivors')} for mode in ('off', 'on')}
    assert totals['off']['attempts'] == totals['on']['attempts'] == 64
    return dict(status='all128_original_gate_rows_and8_raw_contact_force_traces_recomputed',
        manifest_sha256=sha(run/'manifest.json'), source_commit=source_commit,
        source_files_verified=len(m['source_hashes']), all_initial_physical_actor_rng_pairs_exact=True,
        maximum_metric_roundtrip_error=maximum, original_gate_decisions_exact=True,
        full500Hz_contact_force_masks_bindings_and_motor_caps_recomputed=True,
        totals=totals, reviewed=reviewed, analysis_source_sha256=sha(__file__),
        accepted_preflight=True, no_learning=True, accepted=False, hardware_qualified=False,
        recovery_enabled=False, independent3600_unconsumed=True,
        scope='Exposed64 starts per paired member, full-box estimate only. Physics-path evidence '
              'and original numerical scores, not a force-trained policy or independent qualification.')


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
        root = args.run.resolve().parent.parent
        assert sha(root/'tools/archive_experiment.py') == sha(args.run/'frozen/tools/archive_experiment.py')
        receipt = json.loads(subprocess.check_output([sys.executable, '-m', 'tools.archive_experiment',
            '--run', str(args.run)], cwd=root, text=True,
            env=dict(os.environ, PYTHONPATH=str(root/'src')+os.pathsep+str(root))))
        receipt.update(manifest_sha256=result['manifest_sha256'],
            review_sha256=sha(args.run/'independent_review.json'), totals=result['totals'], accepted_preflight=True)
        print(json.dumps(receipt), flush=True)
    else:
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
