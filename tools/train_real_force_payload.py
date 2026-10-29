"""Review-gated600-update real-force/dense-yaw continuation from retained68."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES
from tools.contact_force_cases import contact_force_cases
from tools.diagnose_robustness import evaluation_command
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_distributed_payload import setup
from tools.train_payload import sha
from tools.train_privileged_payload import evaluation_cases
from tools.train_robustness import freeze_source

PARENT = '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'


def terminal_checkpoint(parent,candidate):
    import torch

    assert candidate['iter']-parent['iter'] == 599
    for key in ('actor_state_dict','critic_state_dict'):
        assert parent[key].keys() == candidate[key].keys()
        assert all(v.shape == parent[key][name].shape and torch.isfinite(v).all()
                   for name,v in candidate[key].items())
        assert any(not torch.equal(v,parent[key][name]) for name,v in candidate[key].items())
    assert candidate['actor_state_dict']['mlp.0.weight'].shape == (128,270)
    assert candidate['critic_state_dict']['mlp.0.weight'].shape == (128,47)
    assert torch.equal(candidate['actor_state_dict']['distribution.std_param'],
                       torch.full((10,),.04))
    old,new = parent['optimizer_state_dict'],candidate['optimizer_state_dict']
    assert old['param_groups'] == new['param_groups']
    assert all(g['lr'] == 1.5e-5 for g in new['param_groups'])
    assert old['state'].keys() == new['state'].keys() and len(new['state']) == 16
    for key,state in new['state'].items():
        assert state.keys() == old['state'][key].keys()
        assert all(torch.isfinite(v).all() for v in state.values())
        assert float(state['step']-old['state'][key]['step']) == 12000
    return dict(iteration_increment=599,all16_adam_step_increments=12000,
                actor_dimension=270,critic_dimension=47,stored_std=.04,learning_rate=1.5e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--native-test-log',type=Path)
    parser.add_argument('--continue-reviewed',type=Path)
    parser.add_argument('--review-sha256')
    parser.add_argument('--uniform-yaw-weight',type=float,choices=(-.5,0.),default=-.5,
                        help='0 is the preregistered force-only control from parent68')
    parser.add_argument('--parent-anchor',action='store_true',
                        help='Bounded v17 continuation with frozen parent68 mean-action loss')
    args = parser.parse_args()
    if (not args.name.replace('_','').isalnum()
            or bool(args.continue_reviewed) != bool(args.review_sha256)):
        parser.error('Safe run name and paired continuation review/hash required')
    if args.parent_anchor and args.uniform_yaw_weight!=0.:
        parser.error('The parent-anchor control retains the86 zero-extra-yaw objective')
    root = Path(__file__).resolve().parents[1]
    out = root/'outputs'/args.name
    assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
    if args.continue_reviewed:
        assert args.native_test_log is None and out.is_dir()
        m = json.loads((out/'manifest.json').read_text())
        assert m['uniform_yaw_weight']==args.uniform_yaw_weight
        assert m.get('parent_anchor_enabled',False)==args.parent_anchor
        assert m['status'] == 'awaiting_preflight_review'
        assert args.continue_reviewed.resolve() == (out/'preflight_review.json').resolve()
        assert sha(args.continue_reviewed) == args.review_sha256
        assert sha(out/'manifest.json') == sha(out/'preflight_manifest.json')
        proof = json.loads(args.continue_reviewed.read_text())
        assert proof['preflight_manifest_sha256'] == sha(out/'preflight_manifest.json')
        for key in ('accepted_preflight','no_optimizer_update','all512x6000_force_ticks_recomputed',
            'raw_dense_yaw_cost_recomputed',
            'all512_worlds11_bodies3_backends3_property_snapshots_recomputed',
            'loaded_model_and_optimizer_before_after_recomputed',
            'cleanup_and_nominal_zero_forces_verified'):
            assert proof[key],key
        assert proof['declared_yaw_variant_verified']
        assert proof['uniform_yaw_weight']==m['uniform_yaw_weight']
        if args.parent_anchor:
            assert proof['parent_anchor_preflight_verified']
        assert proof['original16_control_passed'] == 16
        assert sha(out/'probe_force.json') == m['probe_sha256']
        assert sha(__file__) == m['source_hashes']['tools/train_real_force_payload.py']
        frozen = out/'frozen'
        environment = dict(os.environ,PYTHONPATH=str(frozen/'src')+os.pathsep+str(frozen))
        m['preflight_review_sha256'] = args.review_sha256
    else:
        assert args.native_test_log is not None and not out.exists()
        tests = args.native_test_log.read_text()
        expected_tests = 1115 if args.parent_anchor else 1106
        assert (str(expected_tests)+' passed' in tests
                and ' failed' not in tests and 'ERROR ' not in tests)
        old = root/'outputs/robust68_cycle_lateral_drift_weight1_20261029'
        verified83 = root/'outputs/diag83_parent68_ground_force_pairs_20261029'
        assert sha(verified83/'independent_review.json') == (
            '2a7eb92e1dfaaef36cdbb167f1a82bee37a311e9ea8886a96e0322dd42efe922')
        assert sha(old/'manifest.json') == (
            'b4f4138ad2f5f8501bc6f931fdb03c13b9a714e13c94c114956403c062eb7d34')
        parent = json.loads((old/'manifest.json').read_text())
        assert sha(parent['candidate']) == PARENT
        motivating_reviews = []
        if args.uniform_yaw_weight==0.:
            for folder,digest in (
                ('robust84r2_real_force_dense_yaw_20261029',
                 '7da5b4c36591340279dc4e0f3fa810cea8eacb5a03dea09e15e01bbc441d8761'),
                ('diag85_camera_policy68_vs84_20261029',
                 '4044180c4f548f095c9547a130fa7504d345f5ce6dbe5788d08d6a8dacea200e'),
            ):
                previous = root/'outputs'/folder
                assert sha(previous/'independent_review.json')==digest
                checked = json.loads((previous/'independent_review.json').read_text())
                assert checked['manifest_sha256']==sha(previous/'manifest.json')
                assert checked['accepted'] is False and checked['hardware_qualified'] is False
                motivating_reviews.append(previous)
        drift_directory = None
        if args.parent_anchor:
            previous = root/'outputs/robust86_force_only_control_20261029'
            assert sha(previous/'independent_review.json')==(
                '7f22d36649e1a21e056f83cc8608443a2f36ba3aa44bc2665c041684c64cc025')
            motivating_reviews.append(previous)
            drift_directory = root/'outputs/diag88r2_actor_input_drift68_vs86_20261029'
            drift = json.loads((drift_directory/'action_drift_review.json').read_text())
            assert drift['manifest_sha256']==sha(drift_directory/'manifest.json')
            assert drift['original_gate_decisions_exact'] and drift['no_training']
            assert len(drift['rows'])==4 and not drift['accepted']
        out.mkdir()
        frozen,hashes,environment = freeze_source(root,out)
        assets = frozen/'outputs/payload63_estimates'
        assets.mkdir()
        original_assets = (root/'outputs/diag76_middle_roi_controller68_line_matrix_20261029'
                           /'frozen/outputs/payload63_estimates')
        for name,digest in zip(CASE_NAMES,METADATA_HASHES,strict=True):
            source = original_assets/(name+'.json')
            assert sha(source) == digest
            assert sha(source.with_suffix('.usd')) == json.loads(
                source.read_text())['payload_sha256']
            shutil.copy2(source,assets/source.name)
            shutil.copy2(source.with_suffix('.usd'),assets/source.with_suffix('.usd').name)
        checkpoint = frozen/'outputs/robust_inputs/parent68_real_force84.pt'
        assert not checkpoint.exists()
        shutil.copy2(parent['candidate'],checkpoint)
        shutil.copy2(args.native_test_log,out/'native_tests.log')
        shutil.copy2(verified83/'independent_review.json',out/'contact83_review.json')
        for previous in motivating_reviews:
            for filename in ('manifest.json','independent_review.json'):
                shutil.copy2(previous/filename,out/(previous.name+'_'+filename))
        if drift_directory is not None:
            for filename in ('manifest.json','action_drift_review.json'):
                shutil.copy2(drift_directory/filename,out/('drift88_'+filename))
        runtime = out/'runtime_sources'
        runtime.mkdir()
        site = Path(sysconfig.get_path('purelib'))
        for source in (verified83/'runtime_sources').glob('*.py'):
            shutil.copy2(source,runtime/source.name)
        shutil.copy2(site/'isaaclab/source/isaaclab/isaaclab/managers/reward_manager.py',
                     runtime/'reward_manager.py')
        if args.parent_anchor:
            import inspect

            from rsl_rl.extensions import Symmetry

            shutil.copy2(inspect.getfile(Symmetry),runtime/'symmetry.py')
        seed,settings = setup(assets/'centered_full_box.usd')
        settings += ['env.events.payload_distribution.params.metadata_directory='+str(assets),
            'env.rewards.cycle_lateral_drift.weight=-1.0',
            'env.force_receipt_directory='+str(frozen/'outputs/force_training_receipts'),
            'env.rewards.normalized_body_yaw.weight='+str(args.uniform_yaw_weight)]
        basic,extended = evaluation_cases(assets)
        m = dict(status='preflight',source_commit=subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=root,text=True).strip(),source_hashes=hashes,
            parent_sha256=PARENT,checkpoint=str(checkpoint),
            training_task=('DoubleFeet-ParentAnchoredRealForceWalk-v17' if args.parent_anchor
                           else 'DoubleFeet-RealForceCycleWalk-v16'),
            training_seed=seed,iterations=600,training_num_envs=512,rollout_steps=48,
            uniform_yaw_weight=args.uniform_yaw_weight,native_tests_passed=expected_tests,
            parent_anchor_enabled=args.parent_anchor,
            training_overrides=settings,cases=basic,extended_cases=extended,
            force_cases=contact_force_cases(assets),results=[],actor_dimension=270,critic_dimension=47,
            accepted=False,hardware_qualified=False,recovery_enabled=False,independent3600_unconsumed=True,
            scope=('Training-only parent68 action anchor0.05/std0.03; native mirror loss retained. '
                   if args.parent_anchor else '')+
                  ('Force-only control: extra uniform yaw term disabled; original support-yaw '
                   'reward unchanged. ' if args.uniform_yaw_weight==0. else
                   'Actual COM forces plus extra uniform yaw penalty. ')+
                  'Original192 gates/controller76 and512 auxiliary retained, '
                  'plus128 exposed paired force starts. Not full sim2real or get-up qualification.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')

    def run(name,command):
        m.update(current_job=name,current_command=command)
        save()
        with (out/(name+'.log')).open('x') as log:
            subprocess.run(command,cwd=frozen,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)

    def evaluate(phase,checkpoint,cases,force=False):
        for case in cases:
            name = phase+'_'+case['name']
            rp,mp = out/(name+'.json'),out/(name+'_motion.npz')
            command = evaluation_command(sys.executable,case,checkpoint,rp)+[
                '--initial-state-audit','--motion-trace',str(mp)]
            if force:
                command += ['--contact-force-mode',case['mode'],'--contact-force-trace',
                            str(out/(name+'_force.npz'))]
            run(name,command)
            report = json.loads(rp.read_text())
            result = assess(case,report,checkpoint)
            scores,error = recompute(case,report,load_trace(mp,report))
            m['results'].append(result | dict(name=name,report_sha256=sha(rp),motion_sha256=sha(mp),
                per_environment_raw_recomputation=scores,maximum_metric_error=error))
            save()

    save()
    try:
        assert sha(m['checkpoint']) == PARENT
        assert all(sha(frozen/name) == digest for name,digest in m['source_hashes'].items())
        settings = m['training_overrides']
        if not args.continue_reviewed:
            run('probe_force',[sys.executable,'-u','-m','tools.probe_real_force',
                '--checkpoint',m['checkpoint'],'--checkpoint-sha256',PARENT,
                '--task',m['training_task'],
                '--uniform-yaw-weight',str(m['uniform_yaw_weight']),
                '--output',str(out/'probe_force.json'),
                *[arg for item in settings for arg in ('--override',item)]])
            p = json.loads((out/'probe_force.json').read_text())
            assert p['accepted_preflight']
            m['probe_sha256'] = sha(out/'probe_force.json')
            evaluate('before',m['checkpoint'],m['cases'][:1])
            m['status'] = 'awaiting_preflight_review'
            save()
            shutil.copy2(out/'manifest.json',out/'preflight_manifest.json')
            print(json.dumps(dict(status=m['status'],run=str(out))),flush=True)
            return
        m['status'] = 'training'
        run('train',[sys.executable,'-u','-m','tools.train_iteration',
            '--task',m['training_task'],'--name',args.name,'--iterations','600','--num-envs','512',
            '--eval-num-envs','512','--seed',str(m['training_seed']),'--checkpoint',m['checkpoint'],
            *[arg for item in settings for arg in ('--override',item)]])
        inner = json.loads((frozen/'outputs/iterations'/args.name/'manifest.json').read_text())
        candidate = Path(inner['checkpoint'])
        import torch

        audit = terminal_checkpoint(
            torch.load(m['checkpoint'],map_location='cpu',weights_only=False),
            torch.load(candidate,map_location='cpu',weights_only=False))
        if args.parent_anchor:
            from tools.parent_anchor_checks import verify_parent_anchor

            audit['parent_anchor'] = verify_parent_anchor(
                torch.load(candidate,map_location='cpu',weights_only=False)['parent_anchor_audit'],
                torch.load(m['checkpoint'],map_location='cpu',weights_only=False),600)
        m.update(status='evaluating',candidate=str(candidate),candidate_sha256=sha(candidate),
                 terminal_checkpoint_audit=audit)
        evaluate('after',candidate,m['cases'])
        evaluate('after_extended',candidate,m['extended_cases'])
        evaluate('after_force',candidate,m['force_cases'],force=True)
        assert all(sha(frozen/name) == digest for name,digest in m['source_hashes'].items())
        m['status'] = 'awaiting_analysis'
        save()
        print(json.dumps(dict(status=m['status'],candidate_sha256=m['candidate_sha256'])),flush=True)
    except Exception as exc:
        m.update(status='error',error=repr(exc))
        save()
        raise


if __name__ == '__main__':
    main()
