"""Recompute original scores and compare three frozen actors on captured inputs."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from doublefeet_rl.parameters import ACTION_SCALE, JOINT_NAMES
from tools.audit_feedback_timing import compare_initial
from tools.export_actor_checked import actor_module
from tools.review_contact_force import review_force
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha


def action_differences(reference, candidate):
    delta = candidate.astype(np.float64)-reference.astype(np.float64)
    requested = (np.clip(candidate,-1,1)-np.clip(reference,-1,1))*np.array(ACTION_SCALE)
    kl = np.sum(delta**2,axis=-1)/(2*.03**2)
    return dict(samples=len(delta),effective_training_std=.03,
        equal_covariance_gaussian_kl_mean=float(kl.mean()),
        equal_covariance_gaussian_kl_p95=float(np.percentile(kl,95)),
        per_joint={name:dict(raw_mean_change=float(delta[:,i].mean()),
            raw_rms_change=float(np.sqrt(np.mean(delta[:,i]**2))),
            raw_maximum_absolute_change=float(np.max(np.abs(delta[:,i]))),
            clipped_requested_target_rms_change_rad=float(np.sqrt(np.mean(requested[:,i]**2))),
            clipped_requested_target_p95_change_rad=float(np.percentile(abs(requested[:,i]),95)))
            for i,name in enumerate(JOINT_NAMES)},
        scope='Same cached input; requested targets precede delay/filter/rate limit. '
              'Not actual joint error, deployment KL, causality or a new acceptance gate.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    output = run/'action_drift_review.json'
    assert not output.exists()
    m = json.loads((run/'manifest.json').read_text())
    assert m['status']=='awaiting_analysis' and m['no_training'] and len(m['results'])==4
    frozen = run/'frozen'
    assert all(sha(frozen/name)==digest for name,digest in m['source_hashes'].items())
    for path in (Path(__file__).with_name('evaluate_policy.py'),
                 Path(__file__).with_name('review_motion_scores.py'),
                 Path(__file__).with_name('export_actor_checked.py')):
        assert sha(path)==m['source_hashes']['tools/'+path.name]
    torch.set_num_threads(1)
    actors = {}
    for label,model in m['models'].items():
        assert sha(model['checkpoint'])==model['sha256']
        state = torch.load(io.BytesIO(Path(model['checkpoint']).read_bytes()),
                           map_location='cpu',weights_only=False)
        actors[label]=actor_module(state['actor_state_dict'],'v5_requested_action_memory_270')
        actors[label].requires_grad_(False)
    cases = {case['name']:case for case in m['cases']}
    rows,reports = [],{}
    for saved in m['results']:
        name = saved['name']
        case = cases[name]
        rp,mp,ap = (run/(name+s) for s in ('.json','_motion.npz','_actor.npz'))
        for path,key in ((rp,'report_sha256'),(mp,'motion_sha256'),(ap,'actor_inputs_sha256')):
            assert sha(path)==saved[key]
        report = json.loads(rp.read_text())
        trace = load_trace(mp,report)
        scores,error = recompute(case,report,trace)
        assert all(a['stage_failures']==b['stage_failures']
                   and a['line_failures']==b['line_failures']
                   for a,b in zip(scores,saved['per_environment_raw_recomputation'],strict=True))
        with np.load(ap,allow_pickle=False) as raw:
            observation,actions,active = (raw[k] for k in (
                'observations','raw','first_active_before'))
            metadata = json.loads(raw['metadata_utf8'].tobytes())
            assert metadata['evaluator_report_sha256']==sha(rp)
            assert metadata['evaluator_motion_sha256']==sha(mp)
            assert metadata['native_method_restored'] and metadata['no_learning']
        assert observation.shape==actions.shape[:2]+(270,) and actions.shape[-1]==10
        assert np.isfinite(observation).all() and np.isfinite(actions).all()
        with np.load(mp,allow_pickle=False) as raw:
            assert np.array_equal(actions,raw['raw'])
            assert np.array_equal(active[1:],raw['first_active'][:-1]) and active[0].all()
        flat = torch.from_numpy(observation.reshape(-1,270))
        predictions = {}
        with torch.inference_mode():
            for label,model in actors.items():
                predictions[label]=torch.cat([model(batch) for batch in flat.split(1024)]).numpy()
        driving = predictions[case['model']].reshape(actions.shape)
        maximum = float(abs(driving-actions).max())
        np.testing.assert_allclose(driving,actions,atol=1e-5,rtol=1e-5)
        quality = active & (np.arange(len(active))[:,None]*.02>=1.)
        assert quality.any()
        selected = {k:v[quality.reshape(-1)] for k,v in predictions.items()}
        comparisons = {label:action_differences(selected['parent68'],selected[label])
                       for label in ('candidate84','candidate86')}
        physical = None
        if 'mode' in case:
            physical = review_force(run/(name+'_force.npz'),report,trace,case['mode'],frozen)
        rows.append(dict(name=name,driving_model=case['model'],
            original_raw_scores=scores,maximum_metric_roundtrip_error=error,
            native_vs_independent_mlp_maximum_action_error=maximum,
            samples_including_startup=int(active.sum()),samples_after1s=int(quality.sum()),
            comparisons=comparisons,physical=physical))
        reports[name]=report
    pairings = {}
    for name in reports:
        if name.startswith('parent68_'):
            peer=name.replace('parent68_','candidate86_',1)
            pairings[name]=compare_initial(reports[name],reports[peer],{})
            assert all(pairings[name].values())
    result = dict(status='four_exposed_runs_actual_actor_inputs_and_actions_recomputed',
        manifest_sha256=sha(run/'manifest.json'),source_commit=m['source_commit'],
        analysis_source_sha256=sha(__file__),models=m['models'],rows=rows,
        original_gate_decisions_exact=True,initial_physical_and_feedback_pairings=pairings,
        no_training=True,accepted=False,hardware_qualified=False,recovery_enabled=False,
        independent3600_unconsumed=True,
        limitations='Descriptive action drift on two closed-loop input distributions. '
                    'No unique cause inferred, no historical scores replaced, no model promoted.')
    with output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'],review_sha256=sha(output),
        summaries=[dict(name=r['name'],samples=r['samples_after1s'],
            candidate86_mean_kl=r['comparisons']['candidate86'][
                'equal_covariance_gaussian_kl_mean']) for r in rows])),flush=True)


if __name__=='__main__':
    main()
