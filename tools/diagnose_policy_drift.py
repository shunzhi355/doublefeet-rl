"""Four exposed no-learning runs, capturing actual inputs for action-drift review."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.diagnose_robustness import evaluation_command
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha
from tools.train_robustness import freeze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    assert args.name.replace('_','').isalnum()
    root = Path(__file__).resolve().parents[1]
    old = root/'outputs/robust86_force_only_control_20261029'
    assert sha(old/'independent_review.json')==(
        '7f22d36649e1a21e056f83cc8608443a2f36ba3aa44bc2665c041684c64cc025')
    prior = json.loads((old/'manifest.json').read_text())
    proof = json.loads((old/'independent_review.json').read_text())
    assert proof['manifest_sha256']==sha(old/'manifest.json')
    assert not proof['accepted'] and proof['all336_raw_gate_rows_recomputed']
    assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
    out = root/'outputs'/args.name
    out.mkdir()
    frozen,hashes,environment = freeze_source(root,out)
    # The evaluator, physics, controller and gates are byte-identical to86.
    excluded = {'tools/capture_actor_inputs.py','tools/diagnose_policy_drift.py'}
    for name,digest in prior['source_hashes'].items():
        if (name.startswith('src/') or name in ('tools/evaluate_policy.py',
                'tools/motion_trace.py','tools/contact_force_trace.py')) and name not in excluded:
            assert hashes[name]==digest,('Unexpected runtime change',name)
    inputs = frozen/'outputs/policy_drift_inputs'
    inputs.mkdir()
    models = {}
    for label,source,digest in (
        ('parent68',Path(prior['checkpoint']),prior['parent_sha256']),
        ('candidate86',Path(prior['candidate']),prior['candidate_sha256']),
    ):
        assert sha(source)==digest
        target = inputs/(label+'.pt')
        shutil.copy2(source,target)
        models[label]=dict(checkpoint=str(target),sha256=digest)
    previous84 = root/'outputs/robust84r2_real_force_dense_yaw_20261029'
    old84 = json.loads((previous84/'manifest.json').read_text())
    assert sha(previous84/'independent_review.json')==(
        '7da5b4c36591340279dc4e0f3fa810cea8eacb5a03dea09e15e01bbc441d8761')
    assert sha(old84['candidate'])==old84['candidate_sha256']
    shutil.copy2(old84['candidate'],inputs/'candidate84.pt')
    models['candidate84']=dict(checkpoint=str(inputs/'candidate84.pt'),
                               sha256=old84['candidate_sha256'],offline_comparison_only=True)
    assets = frozen/'outputs/payload63_estimates'
    shutil.copytree(old/'frozen/outputs/payload63_estimates',assets)
    cases = [next(c for c in prior['force_cases'] if c['mode']=='on' and c['seed']==119),
             next(c for c in prior['cases'] if c['name']=='mixed_line')]
    jobs = []
    for label in ('parent68','candidate86'):
        for original in cases:
            case = copy.deepcopy(original)
            case.update(name=label+'_'+original['name'],model=label)
            case['overrides']=[s.replace(str(old/'frozen/outputs/payload63_estimates'),str(assets))
                               for s in case['overrides']]
            jobs.append(case)
    m = dict(status='evaluating',source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=root,text=True).strip(),source_hashes=hashes,
        reference86_manifest_sha256=sha(old/'manifest.json'),
        reference86_review_sha256=sha(old/'independent_review.json'),models=models,cases=jobs,
        results=[],no_training=True,accepted=False,hardware_qualified=False,
        recovery_enabled=False,independent3600_unconsumed=True,
        scope='Parent68 and terminal86 each drive one30s actual-force-on119 case and one150s '
              'mixed-line3311 case. Capture exact cached270 actor inputs with one original '
              'policy call per step. Compare all three actors offline on the same natural inputs. '
              'Mixed line retains its historical root-velocity pushes; no hidden test consumed. '
              'Fresh numerical trajectories are diagnostic and do not replace old scores.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')

    save()
    try:
        for case in jobs:
            name = case['name']
            rp,mp,ap = (out/(name+s) for s in ('.json','_motion.npz','_actor.npz'))
            checkpoint = models[case['model']]['checkpoint']
            argv = evaluation_command(sys.executable,case,checkpoint,rp)[4:]+[
                '--initial-state-audit','--motion-trace',str(mp)]
            if 'mode' in case:
                argv += ['--contact-force-mode',case['mode'],'--contact-force-trace',
                         str(out/(name+'_force.npz'))]
            arguments = out/(name+'_arguments.json')
            arguments.write_text(json.dumps(argv,indent=2)+'\n')
            m.update(current_job=name)
            save()
            with (out/(name+'.log')).open('x') as log:
                subprocess.run([sys.executable,'-u','-m','tools.capture_actor_inputs',
                    '--arguments',str(arguments),'--output',str(ap)],cwd=frozen,env=environment,
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            report = json.loads(rp.read_text())
            scores,error = recompute(case,report,load_trace(mp,report))
            m['results'].append(assess(case,report,checkpoint)|dict(name=name,
                report_sha256=sha(rp),motion_sha256=sha(mp),actor_inputs_sha256=sha(ap),
                per_environment_raw_recomputation=scores,maximum_metric_error=error))
            save()
        assert all(sha(frozen/name)==digest for name,digest in hashes.items())
        assert all(sha(v['checkpoint'])==v['sha256'] for v in models.values())
        m['status']='awaiting_analysis'
        save()
    except Exception as exc:
        m.update(status='error',error=repr(exc))
        save()
        raise


if __name__=='__main__':
    main()
