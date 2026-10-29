"""Finish89 evaluation only after the training-only loader rejects terminal weights.

Preserve the failed pipeline and inner manifest; never repeat an optimizer step.
The auxiliary uses v16's identical physical task and the ordinary inference loader.
All original192 and paired force128 cases remain byte-for-byte unchanged.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from tools.diagnose_robustness import evaluation_command
from tools.parent_anchor_checks import verify_parent_anchor
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha
from tools.train_real_force_payload import terminal_checkpoint


def main():
    import gymnasium as gym
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    root = Path(__file__).resolve().parents[1]
    out = root/'outputs/robust89_parent_anchor_real_force_20261029'
    frozen = out/'frozen'
    m = json.loads((out/'manifest.json').read_text())
    assert m['source_commit']=='d472899379a2ec283a9a2efe760cebe08536df43'
    assert m['status']=='error' and len(m['results'])==1
    receipt_retry = m.get('current_job')=='auxiliary_evaluation'
    if receipt_retry:
        assert 'Force receipt directory must stay in this frozen worktree outputs' in (
            out/'auxiliary_evaluation.log').read_text()
        assert m['evaluation_continuation']['source_sha256']==(
            'dae36279948ba108d15bc477dc96e17fd6007b5d1ec6bc10db52840454e3f0fa')
    assert 'Only the retained68 training parent is authorized' in (out/'train.log').read_text()
    assert all(sha(frozen/name)==value for name,value in m['source_hashes'].items())
    tasks = ('DoubleFeet-RealForceCycleWalk-v16','DoubleFeet-ParentAnchoredRealForceWalk-v17')
    specs = [gym.spec(task) for task in tasks]
    assert specs[0].entry_point==specs[1].entry_point
    assert specs[0].kwargs['env_cfg_entry_point']==specs[1].kwargs['env_cfg_entry_point']
    agents = [resolve_task_config(task,'rsl_rl_cfg_entry_point',
        overrides=['physics=newton_mjwarp',*m['training_overrides']])[1].to_dict()
        for task in tasks]
    assert agents[1]['algorithm'].pop('parent_anchor_coefficient')==.05
    assert agents[1]['algorithm'].pop('parent_anchor_std')==.03
    agents[1]['algorithm']['class_name']=agents[0]['algorithm']['class_name']
    assert agents[0]==agents[1],'Only the training-only algorithm may differ'
    inner_path = frozen/'outputs/iterations'/out.name/'manifest.json'
    inner = json.loads(inner_path.read_text())
    assert inner['status']=='error' and 'checkpoint' in inner
    candidate = Path(inner['checkpoint'])
    parent = torch.load(m['checkpoint'],map_location='cpu',weights_only=False)
    assert sha(m['checkpoint'])==m['parent_sha256']==(
        '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed')
    checkpoint = torch.load(candidate,map_location='cpu',weights_only=False)
    audit = terminal_checkpoint(parent,checkpoint)
    audit['parent_anchor'] = verify_parent_anchor(checkpoint['parent_anchor_audit'],parent,600)
    assert not (inner_path.parent/'evaluation.json').exists()
    copies = ((out/'manifest.json','pipeline_failure_manifest.json'),
                        (inner_path,'inner_failure_manifest.json'),
                        (Path(__file__),'evaluation_continuation_source.py'))
    if receipt_retry:
        copies = ((out/'manifest.json','auxiliary_receipt_failure_manifest.json'),
                  (Path(__file__),'evaluation_continuation_r2_source.py'))
    for source,name in copies:
        assert not (out/name).exists()
        shutil.copy2(source,out/name)
    provenance = dict(no_training=True,physical_task_identical=True,
        agent_equal_except_training_regularizer=True,
        original_training_log_sha256=sha(out/'train.log'),
        original_manifest_sha256=sha(out/'pipeline_failure_manifest.json'),
        original_inner_manifest_sha256=sha(inner_path),source_sha256=sha(__file__),
        reason='Training completed600 updates; training-only parent loader rejected '
               'terminal26964 at auxiliary inference. Use identical v16 physical task '
               'and native PPO inference loader; frozen training sources remain unchanged.',
        failed_force_receipts={p.name:sha(p) for p in
                              (frozen/'outputs/force_training_receipts').glob('*.json')})
    if receipt_retry:
        provenance = m['evaluation_continuation']
        provenance['receipt_retry'] = dict(no_training=True,
            source_sha256=sha(__file__),
            manifest_sha256=sha(out/'auxiliary_receipt_failure_manifest.json'),
            prior_report_sha256=sha(out/'auxiliary_evaluation.json'),
            prior_log_sha256=sha(out/'auxiliary_evaluation.log'),
            reason='Preserve completed auxiliary metrics from failed receipt cleanup; '
                   'rerun same case with receipt directory under frozen outputs. '
                   'No containment guard, source, physics, weights or gate is changed.')
    settings = [s for s in m['training_overrides'] if s.startswith('env.')]
    settings = [s if not s.startswith('env.force_receipt_directory=') else
                'env.force_receipt_directory='+str(frozen/'outputs/auxiliary_force_receipts')
                for s in settings]
    auxiliary_case = dict(task='DoubleFeet-RealForceCycleWalk-v16',seed=219,num_envs=512,
                          seconds=30,overrides=settings)
    m.update(status='evaluating',candidate=str(candidate),candidate_sha256=sha(candidate),
        terminal_checkpoint_audit=audit,evaluation_continuation=provenance,
        auxiliary_case=auxiliary_case,auxiliary_report='auxiliary_evaluation_r2.json')
    m.pop('error',None)
    environment = dict(os.environ,PYTHONPATH=str(frozen/'src')+os.pathsep+str(frozen))

    def save():
        (out/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')

    def run(name,command):
        m.update(current_job=name,current_command=command)
        save()
        with (out/(name+'.log')).open('x') as log:
            subprocess.run(command,cwd=frozen,env=environment,stdout=log,
                           stderr=subprocess.STDOUT,check=True)

    try:
        rp = out/m['auxiliary_report']
        command = evaluation_command(sys.executable,auxiliary_case,candidate,rp)
        command.remove('--observation-noise')  # retain original auxiliary noise-off scope
        run('auxiliary_evaluation_r2',command)
        for phase,cases,force in (
            ('after',m['cases'],False),('after_extended',m['extended_cases'],False),
            ('after_force',m['force_cases'],True),
        ):
            for case in cases:
                name = phase+'_'+case['name']
                rp,mp = out/(name+'.json'),out/(name+'_motion.npz')
                command = evaluation_command(sys.executable,case,candidate,rp)+[
                    '--initial-state-audit','--motion-trace',str(mp)]
                if force:
                    command += ['--contact-force-mode',case['mode'],'--contact-force-trace',
                                str(out/(name+'_force.npz'))]
                run(name,command)
                report = json.loads(rp.read_text())
                result = assess(case,report,candidate)
                scores,error = recompute(case,report,load_trace(mp,report))
                m['results'].append(result | dict(name=name,report_sha256=sha(rp),
                    motion_sha256=sha(mp),per_environment_raw_recomputation=scores,
                    maximum_metric_error=error))
                save()
        assert sha(candidate)==m['candidate_sha256']
        assert all(sha(frozen/name)==value for name,value in m['source_hashes'].items())
        m['status']='awaiting_analysis'
        save()
        print(json.dumps(dict(status=m['status'],candidate_sha256=m['candidate_sha256'])),flush=True)
    except Exception as exc:
        m.update(status='error',error=repr(exc))
        save()
        raise


if __name__=='__main__':
    main()
