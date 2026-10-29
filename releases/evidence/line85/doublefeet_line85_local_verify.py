import hashlib
import importlib.util
import io
import json
from pathlib import Path,PurePosixPath
import subprocess
import sys
import tarfile

ROOT=Path('C:/Users/user/Desktop/四足/控制/doublefeet-rl-robust')
NAME='diag85_camera_policy68_vs84_20261029'
ARCHIVE=ROOT/'outputs/archives'/(NAME+'.tar.gz.download')
BASE=ROOT/'outputs/local_review_line85_20261029'
assert ARCHIVE.stat().st_size==228532347
with ARCHIVE.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
assert digest=='16504a4edeec96d54e2966c2cdef7293d785f788739ad3e386ecf4b40cec529b'
assert not BASE.exists();BASE.mkdir()
actual={}
with tarfile.open(ARCHIVE,'r|gz') as archive:
    for member in archive:
        parts=PurePosixPath(member.name).parts
        assert member.isfile() and parts[0]==NAME and '..' not in parts
        assert not PurePosixPath(member.name).is_absolute() and '\\' not in member.name
        target=BASE.joinpath(*parts).resolve()
        assert target.is_relative_to(BASE.resolve()) and not target.exists()
        target.parent.mkdir(parents=True,exist_ok=True)
        h=hashlib.sha256();count=0
        with archive.extractfile(member) as source,target.open('xb') as destination:
            while block:=source.read(1024*1024):
                destination.write(block);h.update(block);count+=len(block)
        assert count==member.size
        actual[str(PurePosixPath(*parts[1:]))]=dict(sha256=h.hexdigest(),bytes=count)
run=BASE/NAME
inventory=json.loads((run/'ARCHIVE_INVENTORY.json').read_text(encoding='utf-8'))
actual.pop('ARCHIVE_INVENTORY.json')
assert len(actual)==12625 and actual==inventory['files']
m=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
native=json.loads((run/'independent_review.json').read_text(encoding='utf-8'))
assert m['source_commit']=='2c43fc5690d97764b5e3038275a093834ebe9d44'
assert len(m['source_hashes'])==572
names=sorted(m['source_hashes'])
assert all('\n' not in name and '\r' not in name for name in names)
requests=''.join(m['source_commit']+':'+name+'\n' for name in names).encode()
stream=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],input=requests,cwd=ROOT))
for name in names:
    head=stream.readline().decode().strip().split();assert len(head)==3 and head[1]=='blob'
    payload=stream.read(int(head[2]));assert stream.read(1)==b'\n'
    assert payload==(run/'frozen'/name).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==m['source_hashes'][name]
assert not stream.read()
assert actual['manifest.json']['sha256']==native['manifest_sha256']==(
    '3156b8a157f43a4b530283c957d658ade213423ece2415fae1cabbb52e64e867')
assert actual['independent_review.json']['sha256']==(
    '4044180c4f548f095c9547a130fa7504d345f5ce6dbe5788d08d6a8dacea200e')
assert actual['independent_review_source.py']['sha256']==native['analysis_source_sha256']
sys.path[:0]=[str(run/'frozen/src'),str(run/'frozen')]
import numpy as np
import torch
from tools.review_motion_scores import compare_metrics
torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('archived_line85_native_review',run/'independent_review_source.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
replayed=module.review(run)
maximum=compare_metrics(replayed['results'],native['results'])
nonexact=0
for row in m['results']:
    name=row['name']
    with (np.load(run/'references'/(name+'_motion.npz'),allow_pickle=False) as old,
          np.load(run/(name+'_motion.npz'),allow_pickle=False) as new):
        for key,reported in row['historical_replay']['buffers'].items():
            a,b=old[key],new[key]
            assert np.array_equal(a,b)==reported['exact']
            assert (a.shape==b.shape)==reported['shape_equal']
            assert (a.dtype==b.dtype)==reported['dtype_equal']
            if a.shape==b.shape:
                difference=float(np.abs(a.astype(np.float64)-b.astype(np.float64)).max())
                assert difference==reported['maximum_absolute_difference']
            nonexact+=not reported['exact']
assert replayed['decoded_images']==12000 and replayed['controller_samples_replayed']==240000
result=dict(status='all12625_files572_git_sources32_gate_rows12000_images_and240000_controller_samples_replayed',
    archive_sha256=digest,bytes=ARCHIVE.stat().st_size,files=12625,source_files_verified=572,
    manifest_sha256=native['manifest_sha256'],review_sha256=actual['independent_review.json']['sha256'],
    all_inventory_hashes_verified=True,all_source_bytes_match_git_blobs=True,
    raw_gate_rows=32,decoded_images=12000,controller_samples_replayed=240000,
    maximum_native_local_numeric_difference=maximum,all_original_gate_decisions_exact=True,
    historical_nonexact_buffer_count=int(nonexact),historical_replay_differences_independently_confirmed=True,
    observational_equivalence_to_historical_traces=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    no_training=True,accepted=False,hardware_qualified=False,independent3600_unconsumed=True)
with Path(__file__).with_suffix('.json').open('x',encoding='utf-8') as stream:
    json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
