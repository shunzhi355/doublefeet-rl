"""Paired150s exposed camera/controller diagnostics after completed84 review; no learning."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES
from tools.audit_feedback_timing import compare_initial
from tools.diagnose_robustness import evaluation_command
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha
from tools.train_robustness import freeze_source

PARENT = '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'
CANDIDATE = '1b358ea2ffe043f61b93ec214acb30718d37010ea8bd76408b4eb4cfd142535e'


def compare_historical(reference_report, report, reference_motion, motion):
    """Report actual replay differences; never replace historical scores with rerun scores."""
    left,right = copy.deepcopy(reference_report),copy.deepcopy(report)
    right['checkpoint'] = left['checkpoint']
    right['camera_trace_directory'] = left['camera_trace_directory']
    old_usd = next(s for s in left['overrides']
                   if s.startswith('env.scene.robot.spawn.usd_path='))
    right['overrides'] = [old_usd if s.startswith('env.scene.robot.spawn.usd_path=') else s
                          for s in right['overrides']]
    for key in ('motion_trace','initial_visual_controller_state',
                'visual_controller_parameters','camera_capture_pose_trace'):
        if key=='motion_trace' or key not in left:
            left.pop(key,None)
            right.pop(key,None)
    buffers = {}
    with (np.load(reference_motion,allow_pickle=False) as old,
          np.load(motion,allow_pickle=False) as new):
        assert set(old.files)-{'metadata_utf8'} <= set(new.files)
        for key in old.files:
            if key=='metadata_utf8':
                continue
            a,b = old[key],new[key]
            exact = np.array_equal(a,b)
            buffers[key] = dict(exact=exact,shape_equal=a.shape==b.shape,
                dtype_equal=a.dtype==b.dtype,reference_shape=list(a.shape),shape=list(b.shape),
                maximum_absolute_difference=(0. if exact else float(
                    np.abs(a.astype(np.float64)-b.astype(np.float64)).max()))
                if a.shape==b.shape else None)
    return dict(historical_report_equal_after_named_provenance_projection=left==right,
        differing_report_fields=[k for k in left.keys()|right.keys() if left.get(k)!=right.get(k)],
        all_common_raw_buffers_exact=all(v['exact'] for v in buffers.values()),buffers=buffers,
        scope='Named checkpoint/USD/camera-output paths and diagnostic-only fields projected; '
              'replay differences are retained, not tolerated away or used as qualification.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--reference-review-sha256',required=True)
    args = parser.parse_args()
    assert args.name.replace('_','').isalnum()
    root = Path(__file__).resolve().parents[1]
    previous = root/'outputs/robust84r2_real_force_dense_yaw_20261029'
    baseline = root/'outputs/diag76_middle_roi_controller68_line_matrix_20261029'
    assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
    assert sha(previous/'independent_review.json')==args.reference_review_sha256
    proof = json.loads((previous/'independent_review.json').read_text())
    old = json.loads((previous/'manifest.json').read_text())
    assert old['status']=='awaiting_analysis' and proof['all336_raw_gate_rows_recomputed']
    assert proof['manifest_sha256']==sha(previous/'manifest.json')
    assert proof['candidate_sha256']==old['candidate_sha256']==CANDIDATE
    assert proof['original_gate_decisions_exact'] and proof['accepted'] is False
    assert (proof['attempts'],proof['force']['off']['attempts'],
            proof['force']['on']['attempts'])==(192,64,64)
    assert sha(baseline/'independent_review.json')==(
        '30de1c57112c2d4c4681453f3d3c3bc847247038a2ca8fa7e88944d333ef53fe')
    parent_manifest = json.loads((baseline/'manifest.json').read_text())
    assert sha(baseline/'manifest.json')==json.loads(
        (baseline/'independent_review.json').read_text())['manifest_sha256']
    assert sha(old['checkpoint'])==PARENT and sha(old['candidate'])==CANDIDATE
    out = root/'outputs'/args.name
    out.mkdir(exist_ok=False)
    frozen,hashes,environment = freeze_source(root,out)
    assets = frozen/'outputs/payload63_estimates'
    assets.mkdir()
    for name,digest in zip(CASE_NAMES,METADATA_HASHES,strict=True):
        source = previous/'frozen/outputs/payload63_estimates'/(name+'.json')
        assert sha(source)==digest
        assert sha(source.with_suffix('.usd'))==json.loads(source.read_text())['payload_sha256']
        shutil.copy2(source,assets/source.name)
        shutil.copy2(source.with_suffix('.usd'),assets/source.with_suffix('.usd').name)
    inputs = frozen/'outputs/line85_inputs'
    inputs.mkdir()
    models = {}
    for label,source,digest in (('parent68',old['checkpoint'],PARENT),
                                ('candidate84',old['candidate'],CANDIDATE)):
        target = inputs/(label+'.pt')
        shutil.copy2(source,target)
        assert sha(target)==digest
        models[label] = dict(checkpoint=str(target),sha256=digest)
    for folder in (previous,baseline):
        for name in ('manifest.json','independent_review.json'):
            shutil.copy2(folder/name,out/(folder.name+'_'+name))
    helper = baseline/'controller_recurrence_review_source.py'
    assert sha(helper)=='f1c66c75edd97dcbac5cd99e84f190c9899b2ec64b066ab4bb5b5d81dc785f1b'
    shutil.copy2(helper,out/'controller_recurrence_review_source.py')
    references = out/'references'
    references.mkdir()
    cases = []
    reference_hashes = {}
    for label in models:
        source_run = previous if label=='candidate84' else baseline
        source_manifest = old if label=='candidate84' else parent_manifest
        for scene in ('mixed_line','nominal_line'):
            original = next(c for c in old['cases'] if c['name']==scene)
            name = label+'_'+scene
            case = copy.deepcopy(original)
            case.update(name=name,model=label,scene=scene,
                        camera_trace_directory=str(out/(name+'_camera')))
            case['overrides'] = [
                'env.scene.robot.spawn.usd_path='+str(assets/'centered_full_box.usd')
                if s.startswith('env.scene.robot.spawn.usd_path=') else s
                for s in case['overrides']]
            assert (case['seconds'],case['num_envs'],case['seed'])==(
                150,8,3311 if scene=='mixed_line' else 3312)
            ref_name = 'after_'+scene if label=='candidate84' else scene
            ref_result = next(r for r in source_manifest['results'] if r['name']==ref_name)
            for suffix,key in (('.json','report_sha256'),('_motion.npz','motion_sha256')):
                source = source_run/(ref_name+suffix)
                assert sha(source)==ref_result[key]
                target = references/(name+suffix)
                shutil.copy2(source,target)
                reference_hashes[str(target.relative_to(out))] = sha(target)
            cases.append(case)
    m = dict(status='evaluating',source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=root,text=True).strip(),source_hashes=hashes,
        source84_review_sha256=args.reference_review_sha256,models=models,
        references=reference_hashes,cases=cases,results=[],no_training=True,accepted=False,
        hardware_qualified=False,recovery_enabled=False,independent3600_unconsumed=True,
        scope='Four fresh150s exposed3311/3312 cases: parent68 and terminal84 with identical '
              'controller76 and original line gates. Collect cached controller/frame/RGB evidence; '
              'world pose is diagnostic-only. Preserve any historical replay differences. '
              'Mixed line retains historical root-velocity pushes for this comparison; separate84 '
              'force matrix evaluates actual forces. No candidate selection or held-out use.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')

    save()
    reports = {}
    try:
        for case in cases:
            name = case['name']
            rp,mp = out/(name+'.json'),out/(name+'_motion.npz')
            checkpoint = models[case['model']]['checkpoint']
            command = evaluation_command(sys.executable,case,checkpoint,rp)+[
                '--initial-state-audit','--motion-trace',str(mp),'--frame-state-trace',
                '--visual-controller-trace','--camera-trace-dir',case['camera_trace_directory'],
                '--camera-capture-pose-trace']
            m.update(current_job=name,current_command=command)
            save()
            with (out/(name+'.log')).open('x') as log:
                subprocess.run(command,cwd=frozen,env=environment,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
            report = json.loads(rp.read_text())
            result = assess(case,report,checkpoint)
            scores,error = recompute(case,report,load_trace(mp,report))
            reference_report = json.loads((references/(name+'.json')).read_text())
            initial = compare_initial(reference_report,report,{})
            assert all(initial.values()),(name,initial)
            difference = compare_historical(reference_report,report,
                references/(name+'_motion.npz'),mp)
            camera_index = Path(case['camera_trace_directory'])/'trace.json'
            frames = json.loads(camera_index.read_text())['trace']
            assert 0<len(frames)<=3000
            result.update(name=name,model=case['model'],scene=case['scene'],
                report_sha256=sha(rp),motion_sha256=sha(mp),camera_index_sha256=sha(camera_index),
                initial_pairing_vs_historical=initial,historical_replay=difference,
                per_environment_raw_recomputation=scores,maximum_metric_error=error,
                saved_images=len(frames))
            reports[name] = report
            if case['model']=='candidate84':
                pair = compare_initial(reports['parent68_'+case['scene']],report,{})
                assert all(pair.values()),(name,pair)
                result['initial_pairing_between_models'] = pair
            m['results'].append(result)
            save()
        assert all(sha(frozen/name)==digest for name,digest in hashes.items())
        assert all(sha(out/name)==digest for name,digest in reference_hashes.items())
        assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
        m['status']='awaiting_analysis'
        save()
        summary = [{k:r[k] for k in ('name','passed','attempts','survivors','saved_images')}
                   for r in m['results']]
        print(json.dumps(dict(status=m['status'],results=summary)),flush=True)
    except Exception as exc:
        m.update(status='error',error=repr(exc))
        save()
        raise


if __name__=='__main__':
    main()
