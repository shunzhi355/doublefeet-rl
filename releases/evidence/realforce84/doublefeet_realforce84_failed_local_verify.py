import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import numpy as np
import torch

ROOT = Path('C:/Users/user/Desktop/四足/控制/doublefeet-rl-robust')
NAME = 'robust84_real_force_dense_yaw_20261029'
ARCHIVE = ROOT/'outputs/archives'/(NAME+'.tar.gz.download')
DIGEST = '4aebf6318d7fb8d1b94e1cf0e88c97415c1580c51cbb029c63bc17a70d457152'
assert ARCHIVE.stat().st_size == 45223346
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==DIGEST
with tarfile.open(ARCHIVE,'r:gz') as archive:
    members = archive.getmembers()
    assert all(m.isfile() and not m.issym() and not m.islnk() for m in members)
    assert all(PurePosixPath(m.name).parts[0]==NAME
               and '..' not in PurePosixPath(m.name).parts for m in members)
    content = {m.name.removeprefix(NAME+'/'):archive.extractfile(m).read() for m in members}
inventory = json.loads(content.pop('ARCHIVE_INVENTORY.json'))
assert inventory['run']==NAME and len(inventory['files'])==595
assert set(content)==set(inventory['files'])
for name,record in inventory['files'].items():
    assert len(content[name])==record['bytes']
    assert hashlib.sha256(content[name]).hexdigest()==record['sha256']
m,p = (json.loads(content[name]) for name in ('manifest.json','probe_force.json'))
assert m['source_commit']=='5719bec9daff6315dd9c58d90867fd8fa19810b9'
assert m['status']=='error' and m['current_job']=='probe_force'
assert m.get('candidate') is None and not m['results']
assert p['status']=='error' and not p['accepted_preflight'] and p['no_learning']
assert p.get('physics_ticks',0)==0
assert b'1104 passed, 52 warnings' in content['native_tests.log']
assert not any(name.endswith('train.log') or name.endswith('loaded_after.pt')
               or name.endswith('preflight_review.json') for name in content)
with np.load(io.BytesIO(content['probe_force.npz']),allow_pickle=False) as raw:
    assert raw.files and all(raw[name].size==0 for name in raw.files)
assert len(m['source_hashes'])==564
names = sorted(m['source_hashes'])
assert all('\n' not in name and '\r' not in name for name in names)
requests = ''.join(m['source_commit']+':'+name+'\n' for name in names).encode()
blob_stream = io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],
                                                input=requests,cwd=ROOT))
for name in names:
    header = blob_stream.readline().decode().strip().split()
    assert len(header)==3 and header[1]=='blob'
    payload = blob_stream.read(int(header[2])); assert blob_stream.read(1)==b'\n'
    assert payload==content['frozen/'+name]
    assert hashlib.sha256(payload).hexdigest()==m['source_hashes'][name]
assert not blob_stream.read()
checkpoint = content['frozen/outputs/robust_inputs/parent68_real_force84.pt']
assert hashlib.sha256(checkpoint).hexdigest()==m['parent_sha256']==(
    '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed')
parent = torch.load(io.BytesIO(checkpoint),map_location='cpu',weights_only=False)
loaded = torch.load(io.BytesIO(content['loaded_before.pt']),map_location='cpu',weights_only=False)
assert set(loaded)=={'actor_state_dict','critic_state_dict','optimizer_state_dict'}

def exact(left,right):
    assert type(left)==type(right)
    if isinstance(left,torch.Tensor):
        assert left.shape==right.shape and left.dtype==right.dtype and torch.equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:
            exact(left[key],right[key])
    elif isinstance(left,(tuple,list)):
        assert len(left)==len(right)
        for a,b in zip(left,right,strict=True):
            exact(a,b)
    else:
        assert left==right

for name in loaded:
    exact(parent[name],loaded[name])
result = dict(status='all595_inventory_files564_git_sources_and_preintegration_failure_verified',
    archive_sha256=DIGEST,bytes=ARCHIVE.stat().st_size,files=595,
    manifest_sha256=hashlib.sha256(content['manifest.json']).hexdigest(),
    source_commit=m['source_commit'],source_files_verified=564,
    all_inventory_hashes_verified=True,all_source_bytes_match_committed_git_blobs=True,
    raw_physics_trace_empty=True,loaded_actor_critic_optimizer_exact=True,
    no_ppo_started=True,training_policy_result=False,accepted=False,hardware_qualified=False,
    error=str(p.get('error'))[:500],
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
out = Path(__file__).with_suffix('.json')
with out.open('x') as stream:
    json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
