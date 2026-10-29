"""Review terminal v16 weights, original gates, force traces and submission receipts."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from doublefeet_rl.command_scaling import _validate_mlp
from tools.audit_feedback_timing import compare_initial
from tools.compare_auxiliary52 import validate_auxiliary
from tools.contact_force_cases import contact_force_cases
from tools.learning_rate_checks import assert_exact_tree
from tools.parent_anchor_checks import verify_parent_anchor
from tools.refine_payload import assess
from tools.review_contact_force import review_force
from tools.review_motion_scores import compare_metrics, load_trace, recompute
from tools.train_distributed_payload import setup
from tools.train_payload import sha
from tools.train_privileged_payload import evaluation_cases


def review_checkpoint(parent, candidate):
    assert parent['iter'] == 26365 and candidate['iter'] == 26964
    changed = {}
    for key, inputs, outputs, actor in (
        ('actor_state_dict',270,10,True), ('critic_state_dict',47,1,False)
    ):
        _validate_mlp(parent[key],inputs,outputs,actor)
        _validate_mlp(candidate[key],inputs,outputs,actor)
        changed[key] = {}
        for name, value in candidate[key].items():
            assert torch.isfinite(value).all()
            changed[key][name] = float((value-parent[key][name]).abs().max())
        assert max(changed[key].values()) > 0
    assert torch.equal(candidate['actor_state_dict']['distribution.std_param'],
                       torch.full((10,),.04))
    old, new = parent['optimizer_state_dict'],candidate['optimizer_state_dict']
    assert old['param_groups'] == new['param_groups']
    assert all(group['lr'] == 1.5e-5 for group in new['param_groups'])
    assert old['state'].keys() == new['state'].keys() and len(new['state']) == 16
    steps = {}
    for key, state in new['state'].items():
        assert state.keys() == old['state'][key].keys()
        assert all(torch.isfinite(value).all() for value in state.values())
        steps[str(key)] = float(state['step']-old['state'][key]['step'])
        assert steps[str(key)] == 12000
    return dict(changed_parameters=changed,all16_adam_step_increments=steps)


def review_submission_receipt(path, frozen, expected_ticks):
    """Check aggregate declarations without claiming unrecorded backend coverage."""
    receipt = json.loads(path.read_text())
    assert receipt['process_id'] == int(path.stem.removeprefix('force_'))
    assert receipt['physics_dt_s'] == .002 and receipt['callback_cleanup_restored']
    assert receipt['events'] == receipt['resets'] == []  # training capture is disabled
    assert set(receipt['source_sha256']) == {
        'src/doublefeet_rl/real_force.py','src/doublefeet_rl/force_hook.py',
        'src/doublefeet_rl/force_pulse.py'}
    assert all(sha(frozen/name) == digest for name,digest in receipt['source_sha256'].items())
    assert receipt['final_counter'] == expected_ticks
    assert 2500 <= receipt['install_counter'] <= 5000
    assert receipt['physics_ticks_since_install'] == expected_ticks-receipt['install_counter']
    arrays = {name:np.asarray(receipt[name]) for name in (
        'scheduled_pulses','submitted_force_ticks','cancelled_active_pulses',
        'submitted_impulse_N_s','maximum_submitted_force_N')}
    for name,value in arrays.items():
        assert value.shape == ((512,3) if name == 'submitted_impulse_N_s' else (512,))
        assert np.isfinite(value).all()
    scheduled,ticks,cancelled = (arrays[k] for k in (
        'scheduled_pulses','submitted_force_ticks','cancelled_active_pulses'))
    assert all(np.issubdtype(v.dtype,np.integer) and np.all(v>=0)
               for v in (scheduled,ticks,cancelled))
    assert np.all(ticks<=50*scheduled) and np.all(cancelled<=scheduled)
    assert scheduled.sum()>0 and ticks.sum()>0
    # The stable nominal cohort must have no submitted pulse; no per-reset
    # trajectory or hidden post-terminal force is inferred from these totals.
    nominal = np.arange(512)<128  # independently derive the checked quarter-cohort rule
    assert not scheduled[nominal].any() and not ticks[nominal].any()
    assert not cancelled[nominal].any()
    peak,impulse = arrays['maximum_submitted_force_N'],arrays['submitted_impulse_N_s']
    assert np.all((peak>=0)&(peak<=.5+1e-6)) and not peak[nominal].any()
    assert not impulse[nominal].any() and not impulse[:,2].any()
    assert np.all(np.linalg.norm(impulse,axis=-1)<=ticks*.002*.5+1e-5)
    return dict(sha256=sha(path),process_id=receipt['process_id'],physics_ticks=expected_ticks,
        scheduled_nonzero_pulses=int(scheduled.sum()),submitted_nonzero_robot_ticks=int(ticks.sum()),
        cancelled_active_pulses=int(cancelled.sum()),nominal_worlds_zero_submission=128,
        nonnominal_worlds_without_scheduled_pulses=int((scheduled[~nominal]==0).sum()),
        maximum_submitted_force_N=float(peak.max()),callback_cleanup_restored=True,
        aggregate_bounds_verified=True,continuously_recorded_backend_trace=False)


def totals(rows):
    return {key:sum(row[key] for row in rows) for key in ('passed','attempts','survivors')}


def review_anchor_losses(run, candidate):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = list(Path(candidate).parent.glob('events.out.tfevents*'))
    assert len(files)==1
    events = EventAccumulator(str(files[0]),size_guidance={'scalars':0}).Reload()
    values = {}
    for name in ('parent_anchor_normalized_mse','parent_anchor_weighted'):
        rows = events.Scalars('Loss/'+name)
        assert [row.step for row in rows]==list(range(26365,26965))
        values[name] = np.asarray([row.value for row in rows])
        assert np.isfinite(values[name]).all() and (values[name]>=0).all()
    mse,weighted = values.values()
    np.testing.assert_allclose(weighted,.05*mse,rtol=2e-7,atol=1e-10)
    assert mse.max()>0
    return dict(events_path=str(files[0].relative_to(run)),events_sha256=sha(files[0]),
        updates=600,coefficient=.05,all_finite_nonnegative=True,
        coefficient_relation_verified=True,normalized_mse_mean=float(mse.mean()),
        normalized_mse_last=float(mse[-1]),normalized_mse_max=float(mse.max()))


def review(run):
    run = Path(run).resolve()
    root,frozen = run.parent.parent,run/'frozen'
    m = json.loads((run/'manifest.json').read_text())
    assert m['status'] == 'awaiting_analysis' and len(m['results']) == 23
    profiles = {
        '24eb21137bda9d63020419d31d4d4fb36eeebe82': (
            564,1104,'2e3227d14f15dc43b507276ba88d3f4ceef81a2be567586018bff14c8c22dea0',None),
        '51e6115d7bab9e5bbaf9ea8c4e705e2fc1132b86': (
            584,1106,'aacd0127b67539c78e751ead28cd4bf536d9a746ed5070315e9fa6170868a107',0.),
        'd472899379a2ec283a9a2efe760cebe08536df43': (
            602,1115,'1c3509d126c61190dfba1353c18df94f259f7164226ddcf10c2fd807a0abd4f9',0.),
    }
    assert m['source_commit'] in profiles
    source_count,test_count,preflight_digest,yaw_variant = profiles[m['source_commit']]
    anchored = m['source_commit']=='d472899379a2ec283a9a2efe760cebe08536df43'
    assert len(m['source_hashes']) == source_count
    assert all(sha(frozen/name)==digest for name,digest in m['source_hashes'].items())
    assert f'{test_count} passed, 52 warnings' in (run/'native_tests.log').read_text()
    assert (m['iterations'],m['training_num_envs'],m['rollout_steps'],m['training_seed']) == (
        600,512,48,119)
    assert m['training_task'] == ('DoubleFeet-ParentAnchoredRealForceWalk-v17' if anchored
                                  else 'DoubleFeet-RealForceCycleWalk-v16')
    assert m.get('parent_anchor_enabled',False)==anchored
    assets = frozen/'outputs/payload63_estimates'
    assert (m['cases'],m['extended_cases']) == evaluation_cases(assets)
    assert m['force_cases'] == contact_force_cases(assets)
    expected_settings = setup(assets/'centered_full_box.usd')[1]+[
        'env.events.payload_distribution.params.metadata_directory='+str(assets),
        'env.rewards.cycle_lateral_drift.weight=-1.0',
        'env.force_receipt_directory='+str(frozen/'outputs/force_training_receipts')]
    if yaw_variant is not None:
        assert m['uniform_yaw_weight']==yaw_variant==0. and m['native_tests_passed']==test_count
        expected_settings.append('env.rewards.normalized_body_yaw.weight='+str(yaw_variant))
    assert m['training_overrides']==expected_settings
    assert sha(run/'preflight_review.json')==m['preflight_review_sha256']==preflight_digest
    preflight = json.loads((run/'preflight_review.json').read_text())
    assert preflight['accepted_preflight'] and preflight['no_optimizer_update']
    assert preflight['dense_yaw_cuda_float32_replay_exact']
    if yaw_variant is not None:
        assert preflight['declared_yaw_variant_verified']
        assert preflight['uniform_yaw_weight']==yaw_variant
    for key in ('all512x6000_force_ticks_recomputed',
        'all512_worlds11_bodies3_backends3_property_snapshots_recomputed',
        'loaded_model_and_optimizer_before_after_recomputed',
        'cleanup_and_nominal_zero_forces_verified'):
        assert preflight[key]
    assert sha(run/'preflight_review_source.py') == preflight['analysis_source_sha256']
    assert sha(run/'preflight_manifest.json') == preflight['preflight_manifest_sha256']
    probe = json.loads((run/'probe_force.json').read_text())
    assert sha(run/'probe_force.json') == m['probe_sha256']
    assert sha(run/'probe_force.npz') == probe['raw_trace']['sha256']
    assert sha(m['checkpoint']) == m['parent_sha256'] == (
        '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed')
    assert sha(m['candidate']) == m['candidate_sha256']
    parent = torch.load(m['checkpoint'],map_location='cpu',weights_only=False)
    candidate = torch.load(m['candidate'],map_location='cpu',weights_only=False)
    for filename in ('loaded_before.pt','loaded_after.pt'):
        loaded = torch.load(run/filename,map_location='cpu',weights_only=False)
        assert set(loaded)=={'actor_state_dict','critic_state_dict','optimizer_state_dict'}
        for key,value in loaded.items():
            assert_exact_tree(parent[key],value)
    weights = review_checkpoint(parent,candidate)
    recorded = m['terminal_checkpoint_audit']
    expected_audit = dict(iteration_increment=599,all16_adam_step_increments=12000,
        actor_dimension=270,critic_dimension=47,stored_std=.04,learning_rate=1.5e-5)
    if anchored:
        assert preflight['parent_anchor_preflight_verified']
        for key in ('parent_anchor_before','parent_anchor_after'):
            verify_parent_anchor(probe[key],parent,0)
        expected_audit['parent_anchor'] = verify_parent_anchor(
            candidate['parent_anchor_audit'],parent,600)
        weights['parent_anchor'] = expected_audit['parent_anchor']
        weights['parent_anchor_losses'] = review_anchor_losses(run,m['candidate'])
    assert recorded == expected_audit
    log = (run/'train.log').read_text(errors='replace')
    logged_iterations = [int(i) for i in re.findall(r'Learning iteration\s+(\d+)/26965',log)]
    assert logged_iterations == list(range(26365,26965))
    assert [float(v) for v in re.findall(r'Mean action std:\s+([0-9.]+)',log)] == [.03]*600
    lookup = {'before_mixed_walk':m['cases'][0]}
    lookup.update({'after_'+c['name']:c for c in m['cases']})
    lookup.update({'after_extended_'+c['name']:c for c in m['extended_cases']})
    lookup.update({'after_force_'+c['name']:c for c in m['force_cases']})
    assert set(lookup) == {r['name'] for r in m['results']}
    references = {}
    for kind,folder,digest in (
        ('fixed','robust68_cycle_lateral_drift_weight1_20261029',
         'b23b5fbeeed1f8fd6d262bb85b5e1118f3aa797312fa4725313104f703b42250'),
        ('line','diag76_middle_roi_controller68_line_matrix_20261029',
         '30de1c57112c2d4c4681453f3d3c3bc847247038a2ca8fa7e88944d333ef53fe'),
        ('force','diag83_parent68_ground_force_pairs_20261029',
         '2a7eb92e1dfaaef36cdbb167f1a82bee37a311e9ea8886a96e0322dd42efe922'),
    ):
        base = root/'outputs'/folder
        assert sha(base/'independent_review.json')==digest
        previous = json.loads((base/'independent_review.json').read_text())
        assert sha(base/'manifest.json')==previous['manifest_sha256']
        references[kind] = (base,json.loads((base/'manifest.json').read_text()))
    reviewed,reports,pairing,reference_pairing,maximum,count = [],{}, {},{},0.,0
    for result in m['results']:
        name,case = result['name'],lookup[result['name']]
        rp,mp = run/(name+'.json'),run/(name+'_motion.npz')
        assert sha(rp)==result['report_sha256'] and sha(mp)==result['motion_sha256']
        report = json.loads(rp.read_text())
        checkpoint = m['checkpoint'] if name.startswith('before_') else m['candidate']
        expected = assess(case,report,checkpoint)
        assert all(result[k]==value for k,value in expected.items() if k!='name')
        # Matching270/47 checkpoints use the established full SDK load path,
        # whose helper returns None and omits this optional report annotation.
        # Actor-only annotations belong to mismatched98/208-critic inference.
        assert 'policy_loading' not in report
        for flag in ('protected_history_and_mask_unchanged','cpu_torch_rng_unchanged',
            'policy_device_cuda_rng_unchanged','same_run_historical_report_fields_unchanged'):
            assert report['motion_trace'][flag]
        trace = load_trace(mp,report)
        scores,error = recompute(case,report,trace)
        maximum = max(maximum,error,
            compare_metrics(scores,result['per_environment_raw_recomputation']))
        count += len(scores)
        printed,_ = json.JSONDecoder().raw_decode(
            (run/(name+'.log')).read_text().rsplit('EVAL_REPORT ',1)[1])
        assert printed == report
        row = dict(name=name,passed=result['passed'],attempts=result['attempts'],
            survivors=result['survivors'],line='LineFollow' in case['task'],
            report_sha256=sha(rp),motion_sha256=sha(mp),per_environment=scores)
        kind = 'force' if name.startswith('after_force_') else 'line' if row['line'] else 'fixed'
        base,previous = references[kind]
        reference_name = case['name'] if kind!='fixed' else (
            'after_mixed_walk' if name.startswith('before_') else name)
        previous_result = next(r for r in previous['results'] if r['name']==reference_name)
        reference_path = base/(reference_name+'.json')
        assert sha(reference_path)==previous_result['report_sha256']
        reference_report = json.loads(reference_path.read_text())
        reference_pairing[name] = compare_initial(reference_report,report,{})
        assert all(reference_pairing[name].values()),(name,reference_pairing[name])
        row['previous_passed'] = previous_result['passed']
        if name.startswith('after_force_'):
            fp = run/(name+'_force.npz')
            assert sha(fp) == report['contact_force_diagnostic']['sha256']
            row.update(mode=case['mode'],force_sha256=sha(fp),
                physical=review_force(fp,report,trace,case['mode'],frozen))
            if case['mode']=='on':
                pairing[str(case['seed'])] = compare_initial(
                    reports[f"after_force_force_off_seed{case['seed']}"],report,{})
                assert all(pairing[str(case['seed'])].values())
        reviewed.append(row)
        reports[name] = report
    assert count == 336
    before_after = compare_initial(reports['before_mixed_walk'],reports['after_mixed_walk'],{})
    assert all(before_after.values())
    development = [r for r in reviewed if r['name'].startswith(
        ('after_mixed','after_nominal','after_extended_'))]
    forces = [r for r in reviewed if r['name'].startswith('after_force_')]
    assert totals(development)['attempts']==192 and totals(forces)['attempts']==128
    line = [r for r in development if r['line']]
    fixed = [r for r in development if not r['line']]
    assert totals(line)['attempts']==32 and totals(fixed)['attempts']==160
    inner_path = frozen/'outputs/iterations'/run.name/'manifest.json'
    inner = json.loads(inner_path.read_text())
    assert inner['checkpoint']==m['candidate']
    assert inner['status']==('error' if anchored else 'awaiting_analysis')
    assert (inner['task'],inner['iterations'],inner['num_envs'],inner['seed'],
            inner['eval_num_envs']) == (m['training_task'],600,512,119,512)
    aux_path = inner_path.parent/'evaluation.json'
    aux_case = dict(task=m['training_task'],seed=219,num_envs=512,seconds=30,
        overrides=[value for value in m['training_overrides'] if value.startswith('env.')])
    if anchored:
        continuation = m['evaluation_continuation']
        assert continuation['no_training'] and continuation['physical_task_identical']
        assert continuation['agent_equal_except_training_regularizer']
        assert sha(run/'train.log')==continuation['original_training_log_sha256']
        assert sha(run/'pipeline_failure_manifest.json')==continuation['original_manifest_sha256']
        assert sha(inner_path)==sha(run/'inner_failure_manifest.json')==(
            continuation['original_inner_manifest_sha256'])
        assert sha(run/'evaluation_continuation_source.py')==continuation['source_sha256']
        assert continuation['source_sha256']==(
            'dae36279948ba108d15bc477dc96e17fd6007b5d1ec6bc10db52840454e3f0fa')
        failed = json.loads((run/'pipeline_failure_manifest.json').read_text())
        assert failed['status']=='error' and failed['results']==m['results'][:1]
        assert 'Only the retained68 training parent is authorized' in log
        assert not aux_path.exists()
        retry = continuation['receipt_retry']
        assert retry['no_training']
        assert sha(run/'evaluation_continuation_r2_source.py')==retry['source_sha256']==(
            '4c1b26b604f9d7086bbf2a3039f3be9acd7d59ed33d8221f886fdd6d8349fdb7')
        assert sha(run/'auxiliary_receipt_failure_manifest.json')==retry['manifest_sha256']
        assert sha(run/'auxiliary_evaluation.json')==retry['prior_report_sha256']
        assert sha(run/'auxiliary_evaluation.log')==retry['prior_log_sha256']
        failed_aux = json.loads((run/'auxiliary_receipt_failure_manifest.json').read_text())
        assert failed_aux['status']=='error' and failed_aux['current_job']=='auxiliary_evaluation'
        old_aux = json.loads((run/'auxiliary_evaluation.json').read_text())
        weights['failed_receipt_auxiliary_diagnostic_only'] = dict(
            passed=validate_auxiliary(failed_aux['auxiliary_case'],old_aux,m['candidate']),
            attempts=512,survivors=old_aux['survivors'],receipt_available=False)
        assert m['auxiliary_report']=='auxiliary_evaluation_r2.json'
        aux_path = run/m['auxiliary_report']
        aux_case['task']='DoubleFeet-RealForceCycleWalk-v16'
        aux_case['overrides'] = [
            value if not value.startswith('env.force_receipt_directory=') else
            'env.force_receipt_directory='+str(frozen/'outputs/auxiliary_force_receipts')
            for value in aux_case['overrides']]
        assert m['auxiliary_case']==aux_case
        weights['evaluation_continuation']=continuation
    aux = json.loads(aux_path.read_text())
    aux_pass = validate_auxiliary(aux_case,aux,m['candidate'])
    paths = list((frozen/'outputs/force_training_receipts').glob('*.json'))
    assert len(paths)==2
    if anchored:
        assert {p.name:sha(p) for p in paths}==continuation['failed_force_receipts']
        failed_paths = [p for p in paths if json.loads(p.read_text())['final_counter']==0]
        assert len(failed_paths)==1
        stopped = json.loads(failed_paths[0].read_text())
        assert stopped['install_counter'] is None and stopped['callback_cleanup_restored']
        assert stopped['events']==stopped['resets']==[]
        for key in ('scheduled_pulses','submitted_force_ticks','cancelled_active_pulses',
                    'submitted_impulse_N_s','maximum_submitted_force_N'):
            assert not np.asarray(stopped[key]).any()
        paths.remove(failed_paths[0])
        auxiliary_receipts = list((frozen/'outputs/auxiliary_force_receipts').glob('*.json'))
        assert len(auxiliary_receipts)==1
        paths += auxiliary_receipts
        weights['failed_auxiliary_zero_force_receipt_sha256']=sha(failed_paths[0])
    receipts = [review_submission_receipt(path,frozen,json.loads(path.read_text())['final_counter'])
                for path in paths]
    assert sorted(r['physics_ticks'] for r in receipts)==[15000,288000]
    assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
    failures = {}
    for group,rows in (('development',development),('force',forces)):
        reasons = Counter()
        for row in rows:
            for score in row['per_environment']:
                reasons.update(score['stage_failures'])
                if row['line']:
                    reasons.update(score['line_failures'])
        failures[group] = dict(reasons)
    force_totals = {mode:totals([r for r in forces if r['mode']==mode]) for mode in ('off','on')}
    return dict(status='terminal600_updates_original192_and_force128_starts_recomputed',
        manifest_sha256=sha(run/'manifest.json'),candidate_sha256=m['candidate_sha256'],
        source_commit=m['source_commit'],source_files_verified=len(m['source_hashes']),
        training_task=m['training_task'],actor_dimension=270,training_critic_dimension=47,
        uniform_yaw_weight=m.get('uniform_yaw_weight',-.5),
        evaluation_loading='Matching270/47 native full actor/critic/optimizer load; '
            'inference then uses the actor without optimizer updates. Optional actor-only '
            'report annotation is absent, as required by the frozen loader source.',
        preflight_review_sha256=sha(run/'preflight_review.json'),training_updates=600,
        all600_logged_std03=True,**weights,all336_raw_gate_rows_recomputed=True,
        original_gate_decisions_exact=True,maximum_metric_roundtrip_error=maximum,
        **totals(development),fixed_commands=totals(fixed),line=totals(line),
        force=force_totals,force_pairings=pairing,before_after_initial_pairing=before_after,
        initial_pairing_vs68fixed_76lines_83force=reference_pairing,
        force_submission_receipts=receipts,failures=failures,reviewed=reviewed,
        auxiliary=dict(passed=aux_pass,attempts=512,survivors=aux['survivors'],
            report_sha256=sha(aux_path),scores_recomputed_from_reported_metrics=True,
            raw_trace_available=False,observations_corruption=False),
        all_exposed_development_and_force_gates_passed=(totals(development)['passed']==192
            and totals(forces)['passed']==128),
        analysis_source_sha256=sha(__file__),accepted=False,hardware_qualified=False,
        recovery_enabled=False,independent3600_unconsumed=True,
        scope='Exposed192 original starts with controller76 plus128 paired force starts. '
              'Force evaluation has continuously recorded500Hz backend/contact traces; training '
              'and auxiliary receipts are aggregate submitted-force evidence only, supported '
              'by the separate native12s preflight. Auxiliary512 has no raw motion trace/no '
              'actor noise. Wider physical/outer-sensor differences, frozen independent '
              'qualification remain open; fallen get-up is cancelled by user; '
              'no automatic promotion.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--write-and-archive',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = review(args.run)
    if not args.write_and_archive:
        print(json.dumps({key:result[key] for key in (
            'status','passed','attempts','survivors','fixed_commands','line','force','failures','auxiliary')}))
        return
    run = args.run.resolve()
    for name in ('independent_review.json','independent_review_source.py'):
        assert not (run/name).exists()
    site = Path(sysconfig.get_path('purelib'))/'rsl_rl'
    for relative in ('runners/on_policy_runner.py','algorithms/ppo.py'):
        source = site/relative
        target = run/'runtime_sources'/source.name
        assert not target.exists()
        shutil.copy2(source,target)
    result['runtime_source_hashes'] = {
        p.name:sha(p) for p in (run/'runtime_sources').glob('*.py')}
    control86 = result['source_commit']=='51e6115d7bab9e5bbaf9ea8c4e705e2fc1132b86'
    prefix = '/tmp/doublefeet_force86' if control86 else '/tmp/doublefeet_realforce84r2'
    review_log = '_preflight_review.log' if control86 else '_preflight_review_v2.log'
    launch_files = (
        (prefix+'_preflight_launch.sh','preflight_launch.sh'),
        (prefix+'_train_launch.sh','training_launch.sh'),
        (prefix+'_preflight_launch.log','preflight_launcher.log'),
        (prefix+'_train_launch.log','training_launcher.log'),
        (prefix+review_log,'preflight_review.log' if control86 else 'preflight_review_v2.log'),
    )
    if result['source_commit']=='d472899379a2ec283a9a2efe760cebe08536df43':
        prefix = '/tmp/doublefeet_anchor89'
        launch_files = [(prefix+suffix,target) for suffix,target in (
            ('_pipeline_checked.sh','pipeline_launch.sh'),
            ('_pipeline.log','pipeline_launcher.log'),
            ('_native_tests.log','native_test_launcher.log'),
            ('_drift88_review.log','drift88_review_launcher.log'),
            ('_preflight_launch.log','preflight_launcher.log'),
            ('_preflight_review.log','preflight_review.log'),
            ('_train_launch.log','training_launcher.log'),
            ('_eval_continuation.log','evaluation_continuation_launcher.log'),
            ('_eval_continuation_r2.log','evaluation_continuation_r2_launcher.log'),
        )]
    for source_name,target_name in launch_files:
        assert not (run/target_name).exists()
        shutil.copy2(source_name,run/target_name)
    shutil.copy2(__file__,run/'independent_review_source.py')
    with (run/'independent_review.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    root = run.parent.parent
    assert sha(root/'tools/archive_experiment.py')==sha(run/'frozen/tools/archive_experiment.py')
    receipt = json.loads(subprocess.check_output([sys.executable,'-m','tools.archive_experiment',
        '--run',str(run)],cwd=root,text=True,
        env=dict(os.environ,PYTHONPATH=str(root/'src')+os.pathsep+str(root))))
    receipt.update({key:result[key] for key in (
        'manifest_sha256','candidate_sha256','passed','attempts','survivors',
        'fixed_commands','line','force','auxiliary')})
    receipt['review_sha256'] = sha(run/'independent_review.json')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
