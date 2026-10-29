"""Independent saved-pixel, controller-recurrence and original-gate review of85."""

import argparse
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.audit_feedback_timing import compare_initial
from tools.frame_coordinates import rotation_xyzw
from tools.refine_payload import assess
from tools.review_motion_scores import compare_metrics, load_trace, recompute
from tools.train_payload import sha


def stats(value):
    value = np.asarray(value,dtype=np.float64)
    assert np.isfinite(value).all()
    if not value.size:
        return dict(count=0,mean=None,p95=None,maximum=None)
    return dict(count=int(value.size),mean=float(value.mean()),
                p95=float(np.quantile(value,.95)),maximum=float(value.max()))


def review(run):
    run = Path(run).resolve()
    m = json.loads((run/'manifest.json').read_text())
    assert m['status']=='awaiting_analysis' and m['no_training']
    assert len(m['cases'])==len(m['results'])==4
    assert all(sha(run/'frozen'/name)==digest for name,digest in m['source_hashes'].items())
    assert m['source84_review_sha256']==(
        '7da5b4c36591340279dc4e0f3fa810cea8eacb5a03dea09e15e01bbc441d8761')
    old84_name = 'robust84r2_real_force_dense_yaw_20261029'
    old84 = json.loads((run/(old84_name+'_manifest.json')).read_text())
    proof = json.loads((run/(old84_name+'_independent_review.json')).read_text())
    assert sha(run/(old84_name+'_independent_review.json'))==m['source84_review_sha256']
    assert sha(run/(old84_name+'_manifest.json'))==proof['manifest_sha256']
    assert proof['all336_raw_gate_rows_recomputed']
    critical = {'tools/evaluate_policy.py','tools/inference_loading.py',
        'tools/motion_trace.py','tools/visual_controller_trace.py','tools/camera_pose_trace.py'}
    assert all(m['source_hashes'][name]==digest for name,digest in old84['source_hashes'].items()
               if name.startswith('src/') or name in critical)
    assert all(sha(run/name)==digest for name,digest in m['references'].items())
    helper = run/'controller_recurrence_review_source.py'
    assert sha(helper)=='f1c66c75edd97dcbac5cd99e84f190c9899b2ec64b066ab4bb5b5d81dc785f1b'
    spec = importlib.util.spec_from_file_location('controller74_recurrence',helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results,reports = [],{}
    for case,saved in zip(m['cases'],m['results'],strict=True):
        name = case['name']
        assert name==saved['name'] and case['model'] in ('parent68','candidate84')
        assert case['scene'] in ('mixed_line','nominal_line')
        assert (case['seed'],case['seconds'],case['num_envs'])==(
            3311 if case['scene']=='mixed_line' else 3312,150,8)
        model = m['models'][case['model']]
        model_path = run/'frozen/outputs/line85_inputs'/(case['model']+'.pt')
        assert sha(model_path)==model['sha256']
        rp,mp = run/(name+'.json'),run/(name+'_motion.npz')
        assert sha(rp)==saved['report_sha256'] and sha(mp)==saved['motion_sha256']
        report = json.loads(rp.read_text())
        result = assess(case,report,model['checkpoint'])
        assert all(saved[k]==value for k,value in result.items() if k!='name')
        data = load_trace(mp,report)
        scores,error = recompute(case,report,data)
        compare_metrics(scores,saved['per_environment_raw_recomputation'])
        reference = json.loads((run/'references'/(name+'.json')).read_text())
        initial = compare_initial(reference,report,{})
        assert initial==saved['initial_pairing_vs_historical'] and all(initial.values())
        reports[name] = report
        if case['model']=='candidate84':
            pair = compare_initial(reports['parent68_'+case['scene']],report,{})
            assert pair==saved['initial_pairing_between_models'] and all(pair.values())
        h = {key:value.numpy() for key,value in data.items()}
        replay = module.replay_controller(h,report)
        camera = run/(name+'_camera')
        assert sha(camera/'trace.json')==saved['camera_index_sha256']
        records = json.loads((camera/'trace.json').read_text())['trace']
        assert len(records)==saved['saved_images']
        expected_frames = {(i,round((t+1)*.02,5)) for t in range(1,len(h['first_active']),20)
                           for i in range(8) if h['first_active'][t,i]}
        actual_frames = {(r['env'],round(r['time_s'],5)) for r in records}
        assert len(actual_frames)==len(records) and actual_frames==expected_frames
        assert {p.name for p in camera.glob('*.png')}=={r['image'] for r in records}
        matched,maximum_roi_error = 0,0.
        for record in records:
            assert Path(record['image']).name==record['image']
            assert record['pursuit_target_roi']==1 and record['pursuit_pixel_row']==69
            with Image.open(camera/record['image']) as image:
                image.load()
                assert image.size==(160,120) and image.mode=='RGB'
                gray = np.asarray(image).astype(np.float32).mean(-1)/255
            for j,fraction in enumerate((.78,.58,.38)):
                if not record['roi_valid'][j]:
                    continue
                row = round(fraction*119)
                band = gray[row-1:row+2].mean(0)
                lo,hi = band.min(),band.max()
                black = band<lo+np.float32(.4)*(hi-lo)
                starts = np.flatnonzero(black & ~np.r_[False,black[:-1]])
                ends = np.flatnonzero(black & ~np.r_[black[1:],False])
                assert len(starts)==len(ends)
                width = ends-starts+1
                good = ((width>=1)&(width<=24)&(starts>1)&(ends<158)
                        &(hi-lo>.12)&(black.mean()<.55))
                candidates = 1-(starts[good]+ends[good])/159
                assert candidates.size
                difference = float(np.abs(candidates-record['roi_last_valid_centers'][j]).min())
                assert difference<=1e-5
                maximum_roi_error = max(maximum_roi_error,difference)
                matched += 1
        selected_records = copy.deepcopy(records)
        integral_points,integral_valid = module.ground_numpy(records,rotation_xyzw)
        offsets,geometry_valid = module.geometry_numpy(integral_points,
            np.array([r['roi_valid'] for r in records]) & integral_valid)
        recorded_valid = np.array([r['visual_integral']['valid'] for r in records])
        both_valid = geometry_valid & recorded_valid
        recorded_error = np.array([r['visual_integral']['error_m'] for r in records])
        for record in selected_records:
            record['roi_last_valid_centers'][1] = record['pursuit_target_pixel']
        points,valid = module.ground_numpy(selected_records,rotation_xyzw)
        target = np.asarray([r['ground_target_xy'] for r in records])
        assert np.array_equal(valid[:,1],[r['ground_target_valid'] for r in records])
        ground_error = np.linalg.norm(points[:,1]-target,axis=-1)
        assert ground_error.max()<1e-5
        ii = np.array([round(r['time_s']/.02)-1 for r in records])
        ee = np.array([r['env'] for r in records])
        rotation = rotation_xyzw(h['frame_root_quaternion_xyzw'][ii,ee])
        expected_position = h['frame_root_position'][ii,ee]+np.einsum('nij,nj->ni',rotation,
            np.array([r['camera_position_body_m'] for r in records]))
        cached_position = np.array([r['camera_cache']['cached_camera_position'] for r in records])
        q = h['quality_mask']
        gravity = h['frame_gravity_b'].astype(np.float64)
        gravity /= np.linalg.norm(gravity,axis=-1,keepdims=True)
        gyro = h['frame_angular_velocity_b']
        denominator = gravity[...,1]**2+gravity[...,2]**2
        assert np.all(denominator[q]>.25)
        heading_rate = (-gravity[...,2]*gyro[...,2]-gravity[...,1]*gyro[...,1])/denominator
        visual_good = q & h['control_error_valid']
        results.append(dict(name=name,model=case['model'],scene=case['scene'],
            passed=saved['passed'],attempts=8,survivors=saved['survivors'],per_environment=scores,
            report_sha256=sha(rp),motion_sha256=sha(mp),maximum_metric_roundtrip_error=error,
            initial_pairing_vs_historical=initial,historical_replay=saved['historical_replay'],
            full50Hz_controller_recurrence=replay,decoded_images=len(records),
            valid_saved_roi_centers_matched=matched,maximum_roi_error_normalized=maximum_roi_error,
            independent_ground_target_error_m=stats(ground_error),
            independent_integral_geometry_error_m=stats(
                np.abs(offsets[both_valid]-recorded_error[both_valid])),
            independent_integral_geometry_validity_mismatches=int(
                (geometry_valid!=recorded_valid).sum()),
            cached_camera_vs_current_pose_position_error_m=stats(
                np.linalg.norm(cached_position-expected_position,axis=-1)),
            mean_speed_m_s=float(h['speed'][q].mean()),
            mean_speed_error_m_s=float(h['speed_error'][q].mean()),
            mean_base_height_m=float(h['base_height'][q].mean()),
            mean_roll_rad=float(h['roll'][q].mean()),
            mean_absolute_cross_track_m=float(h['cross_track'][q].mean()),
            mean_signed_cross_track_m=float(h['cross_track_signed'][q].mean()),
            mean_body_yaw_error_rad_s=float(h['yaw_error'][q].mean()),
            mean_actual_heading_rate_rad_s=float(heading_rate[q].mean()),
            mean_heading_command_rad_s=float(h['control_heading_rate'][q].mean()),
            mean_heading_error_rad_s=float((heading_rate-h['control_heading_rate'])[q].mean()),
            visual_error_m=stats(h['control_error'][visual_good]),
            visual_valid_fraction=float(visual_good.sum()/q.sum()),
            integral_bias_rad_s=stats(h['control_integral_state'][...,1][q]),
            integral_saturated_fraction=float((np.abs(h['control_integral_state'][...,1][q])
                                                >=.015-1e-6).mean()),
            body_correction_rad_s=stats(h['control_body_correction'][q]),
            body_correction_saturated_fraction=float((np.abs(h['control_body_correction'][q])
                                                       >=.03-1e-6).mean())))
    return dict(status='all32_raw_gate_rows_saved_images_and240000_controller_updates_reviewed',
        manifest_sha256=sha(run/'manifest.json'),source_commit=m['source_commit'],
        source_files_verified=len(m['source_hashes']),results=results,
        decoded_images=sum(r['decoded_images'] for r in results),
        controller_samples_replayed=sum(r['full50Hz_controller_recurrence'][
            'first_active_samples_replayed'] for r in results),
        all_physics_controller_and_evaluator_sources_equal84=True,
        observational_equivalence_to_historical_traces=all(
            r['historical_replay']['all_common_raw_buffers_exact']
            and r['historical_replay']['historical_report_equal_after_named_provenance_projection']
            for r in results),
        analysis_source_sha256=sha(__file__),no_training=True,accepted=False,
        hardware_qualified=False,recovery_enabled=False,independent3600_unconsumed=True,
        scope='Exposed150s paired diagnostics, not qualification or candidate promotion. '
              'Saved RGB witnesses are0.4s apart, not every camera frame. Full50Hz controller '
              'recurrence is independently replayed. Camera clocks and attitude are SDK/model '
              'observations, not real exposure timing or an onboard estimator. World pose and '
              'kinematic heading calculations are diagnostic-only; no feedback modification.')


def main():
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--write-and-archive',action='store_true')
    args = parser.parse_args()
    result = review(args.run)
    if not args.write_and_archive:
        print(json.dumps({key:result[key] for key in (
            'status','decoded_images','controller_samples_replayed',
            'observational_equivalence_to_historical_traces')}))
        return
    run = args.run.resolve()
    assert not (run/'independent_review_source.py').exists()
    shutil.copy2(__file__,run/'independent_review_source.py')
    with (run/'independent_review.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    root = run.parent.parent
    assert sha(root/'tools/archive_experiment.py')==sha(run/'frozen/tools/archive_experiment.py')
    receipt = json.loads(subprocess.check_output([sys.executable,'-m','tools.archive_experiment',
        '--run',str(run)],cwd=root,text=True,
        env=dict(os.environ,PYTHONPATH=str(root/'src')+os.pathsep+str(root))))
    receipt.update(manifest_sha256=result['manifest_sha256'],
        review_sha256=sha(run/'independent_review.json'),decoded_images=result['decoded_images'],
        controller_samples_replayed=result['controller_samples_replayed'])
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
