import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT=Path('C:/Users/user/Desktop/四足/控制/doublefeet-rl-robust')
NAME='robust84r2_real_force_dense_yaw_20261029'
RUN=ROOT/'outputs/local_review_realforce84_20261029'/NAME
sys.path[:0]=[str(RUN/'frozen/src'),str(RUN/'frozen')]
import numpy as np
import torch
from tools.audit_feedback_timing import compare_initial
from tools.compare_auxiliary52 import validate_auxiliary
from tools.learning_rate_checks import assert_exact_tree
from tools.refine_payload import assess
from tools.review_contact_force import review_force
from tools.review_motion_scores import compare_metrics,load_trace,recompute

torch.set_num_threads(1)
inventory=json.loads((RUN/'ARCHIVE_INVENTORY.json').read_text(encoding='utf-8'))

def checked(name):
    path=RUN/name
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==inventory['files'][name]['sha256'],name
    return data

def read_json(name):return json.loads(checked(name))

m=read_json('manifest.json');review=read_json('independent_review.json')
assert m['status']=='awaiting_analysis' and len(m['results'])==23
assert hashlib.sha256(checked('independent_review.json')).hexdigest()==(
    '7da5b4c36591340279dc4e0f3fa810cea8eacb5a03dea09e15e01bbc441d8761')
assert hashlib.sha256(checked('independent_review_source.py')).hexdigest()==review['analysis_source_sha256']
spec=importlib.util.spec_from_file_location('archived_native84_review',RUN/'independent_review_source.py')
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
native_root=PurePosixPath(inventory['source_path'])

def relative(path):return str(PurePosixPath(path).relative_to(native_root))

parent_name,candidate_name=relative(m['checkpoint']),relative(m['candidate'])
assert hashlib.sha256(checked(parent_name)).hexdigest()==m['parent_sha256']
assert hashlib.sha256(checked(candidate_name)).hexdigest()==m['candidate_sha256']
parent=torch.load(io.BytesIO(checked(parent_name)),map_location='cpu',weights_only=False)
candidate=torch.load(io.BytesIO(checked(candidate_name)),map_location='cpu',weights_only=False)
weight_review=native.review_checkpoint(parent,candidate)
assert_exact_tree(weight_review['all16_adam_step_increments'],review['all16_adam_step_increments'])
assert_exact_tree(weight_review['changed_parameters'],review['changed_parameters'])
for name in ('loaded_before.pt','loaded_after.pt'):
    loaded=torch.load(io.BytesIO(checked(name)),map_location='cpu',weights_only=False)
    assert set(loaded)=={'actor_state_dict','critic_state_dict','optimizer_state_dict'}
    for key,value in loaded.items():assert_exact_tree(parent[key],value)
lookup={'before_mixed_walk':m['cases'][0]}
lookup.update({'after_'+c['name']:c for c in m['cases']})
lookup.update({'after_extended_'+c['name']:c for c in m['extended_cases']})
lookup.update({'after_force_'+c['name']:c for c in m['force_cases']})
gold={r['name']:r for r in review['reviewed']}
assert set(lookup)==set(gold)=={r['name'] for r in m['results']}
needed={'fixed':set(),'line':set(),'force':set()}
for name,case in lookup.items():
    kind='force' if name.startswith('after_force_') else 'line' if 'LineFollow' in case['task'] else 'fixed'
    ref=case['name'] if kind!='fixed' else ('after_mixed_walk' if name.startswith('before_') else name)
    needed[kind].add(ref)

def references(folder,expected_review,report_names):
    archive=ROOT/'outputs/archives'/(folder+'.tar.gz')
    desired={folder+'/'+name+'.json' for name in report_names}
    desired|={folder+'/manifest.json',folder+'/independent_review.json'}
    files={}
    with tarfile.open(archive,'r|gz') as stream:
        for member in stream:
            if member.name in desired:
                assert member.isfile()
                files[member.name.removeprefix(folder+'/')]=stream.extractfile(member).read()
    assert set(files)=={name.removeprefix(folder+'/') for name in desired}
    assert hashlib.sha256(files['independent_review.json']).hexdigest()==expected_review
    proof=json.loads(files['independent_review.json']);manifest=json.loads(files['manifest.json'])
    assert hashlib.sha256(files['manifest.json']).hexdigest()==proof['manifest_sha256']
    rows={r['name']:r for r in manifest['results']}
    result={}
    for name in report_names:
        assert hashlib.sha256(files[name+'.json']).hexdigest()==rows[name]['report_sha256']
        result[name]=json.loads(files[name+'.json'])
    return result

old={}
for kind,folder,digest in (
    ('fixed','robust68_cycle_lateral_drift_weight1_20261029',
     'b23b5fbeeed1f8fd6d262bb85b5e1118f3aa797312fa4725313104f703b42250'),
    ('line','diag76_middle_roi_controller68_line_matrix_20261029',
     '30de1c57112c2d4c4681453f3d3c3bc847247038a2ca8fa7e88944d333ef53fe'),
    ('force','diag83_parent68_ground_force_pairs_20261029',
     '2a7eb92e1dfaaef36cdbb167f1a82bee37a311e9ea8886a96e0322dd42efe922'),
):old[kind]=references(folder,digest,needed[kind])
count,maximum=0,0.
reports={};physical=[];pairs={}
for saved in m['results']:
    name=saved['name'];case=lookup[name]
    rp,mp=name+'.json',name+'_motion.npz'
    report=read_json(rp)
    assert hashlib.sha256(checked(rp)).hexdigest()==saved['report_sha256']
    assert hashlib.sha256(checked(mp)).hexdigest()==saved['motion_sha256']
    checkpoint=m['checkpoint'] if name.startswith('before_') else m['candidate']
    expected=assess(case,report,checkpoint)
    assert all(saved[k]==value for k,value in expected.items() if k!='name')
    trace=load_trace(RUN/mp,report)
    scores,error=recompute(case,report,trace)
    maximum=max(maximum,error,compare_metrics(scores,saved['per_environment_raw_recomputation']),
                compare_metrics(scores,gold[name]['per_environment']))
    count+=len(scores)
    kind='force' if name.startswith('after_force_') else 'line' if 'LineFollow' in case['task'] else 'fixed'
    ref=case['name'] if kind!='fixed' else ('after_mixed_walk' if name.startswith('before_') else name)
    pair=compare_initial(old[kind][ref],report,{})
    assert pair==review['initial_pairing_vs68fixed_76lines_83force'][name] and all(pair.values())
    pairs[name]=pair
    if kind=='force':
        fp=name+'_force.npz'
        assert hashlib.sha256(checked(fp)).hexdigest()==report['contact_force_diagnostic']['sha256']
        result=review_force(RUN/fp,report,trace,case['mode'],RUN/'frozen')
        assert compare_metrics(result,gold[name]['physical'])<=1.1e-6
        physical.append(result)
        if case['mode']=='on':
            assert all(compare_initial(reports['after_force_force_off_seed'+str(case['seed'])],report,{}).values())
    reports[name]=report
assert count==336 and len(physical)==8
assert all(compare_initial(reports['before_mixed_walk'],reports['after_mixed_walk'],{}).values())
inner=read_json('frozen/outputs/iterations/'+NAME+'/manifest.json')
aux_name='frozen/outputs/iterations/'+NAME+'/evaluation.json'
aux=read_json(aux_name)
aux_case=dict(task=m['training_task'],seed=219,num_envs=512,seconds=30,
    overrides=[s for s in m['training_overrides'] if s.startswith('env.')])
assert validate_auxiliary(aux_case,aux,m['candidate'])==review['auxiliary']['passed']==427
receipts=[]
for path in (RUN/'frozen/outputs/force_training_receipts').glob('*.json'):
    record=read_json(str(path.relative_to(RUN)).replace('\\','/'))
    receipts.append(native.review_submission_receipt(path,RUN/'frozen',record['final_counter']))
assert sorted(r['physics_ticks'] for r in receipts)==[15000,288000]
assert {r['sha256'] for r in receipts}=={r['sha256'] for r in review['force_submission_receipts']}
preflight=read_json('preflight_review.json')
assert hashlib.sha256(checked('preflight_manifest.json')).hexdigest()==preflight['preflight_manifest_sha256']
assert hashlib.sha256(checked('preflight_review_source.py')).hexdigest()==preflight['analysis_source_sha256']
probe=read_json('probe_force.json')
assert hashlib.sha256(checked('probe_force.npz')).hexdigest()==probe['raw_trace']['sha256']
assert preflight['dense_yaw_cuda_float32_replay_exact']
assert (review['passed'],review['attempts'],review['survivors'])==(138,192,192)
result=dict(status='all336_raw_gate_rows8_force_traces_terminal_weights_and_old_initial_pairs_recomputed',
    archive_sha256='99bc6e086dd255ea14e31890ae2ada5ca7ce7318c1163beeb47bf6924cefcdbd',
    source_commit=m['source_commit'],candidate_sha256=m['candidate_sha256'],
    source_files_verified=564,raw_gate_rows=336,force_traces=8,
    all_original_gate_decisions_exact=True,maximum_metric_roundtrip_error=maximum,
    all23_initial_pairings_vs68_76_83_exact=True,all16_adam12000=True,
    unchanged_loaded_parent_actor_critic_optimizer_verified=True,
    auxiliary_reported_metric_gates_recomputed=427,auxiliary_raw_motion_available=False,
    preflight_native_cuda_proof_bytes_preserved=True,preflight_cuda_replay_rerun_locally=False,
    force_on_ground_samples=sum(p['force_on_ground_samples'] for p in physical),
    maximum_bound_force_error_N=max(p['maximum_bound_force_error_N'] for p in physical),
    passed=138,attempts=192,survivors=192,force=review['force'],
    analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    accepted=False,hardware_qualified=False,independent3600_unconsumed=True)
with Path(__file__).with_suffix('.json').open('x',encoding='utf-8') as stream:
    json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
