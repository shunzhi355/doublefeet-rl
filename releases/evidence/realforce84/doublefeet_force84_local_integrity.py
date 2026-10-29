import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

ROOT = Path('C:/Users/user/Desktop/四足/控制/doublefeet-rl-robust')
NAME = 'robust84r2_real_force_dense_yaw_20261029'
ARCHIVE = ROOT/'outputs/archives'/(NAME+'.tar.gz.download')
BASE = ROOT/'outputs/local_review_realforce84_20261029'
assert ARCHIVE.stat().st_size==421002226
with ARCHIVE.open('rb') as stream:
    digest=hashlib.file_digest(stream,'sha256').hexdigest()
assert digest=='99bc6e086dd255ea14e31890ae2ada5ca7ce7318c1163beeb47bf6924cefcdbd'
assert not BASE.exists()
BASE.mkdir()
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
assert len(actual)==706 and actual==inventory['files']
m=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
r=json.loads((run/'independent_review.json').read_text(encoding='utf-8'))
assert m['source_commit']=='24eb21137bda9d63020419d31d4d4fb36eeebe82'
assert len(m['source_hashes'])==564
names=sorted(m['source_hashes'])
assert all('\n' not in name and '\r' not in name for name in names)
requests=''.join(m['source_commit']+':'+name+'\n' for name in names).encode()
stream=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],input=requests,cwd=ROOT))
for name in names:
    head=stream.readline().decode().strip().split()
    assert len(head)==3 and head[1]=='blob'
    payload=stream.read(int(head[2]));assert stream.read(1)==b'\n'
    assert payload==(run/'frozen'/name).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==m['source_hashes'][name]
assert not stream.read()
assert actual['manifest.json']['sha256']==r['manifest_sha256']==(
    '1254c9a66ced6bfaaa40a0a80404291fad0a7bbfde268787b832751bc4ea2a95')
assert actual['independent_review.json']['sha256']==(
    '7da5b4c36591340279dc4e0f3fa810cea8eacb5a03dea09e15e01bbc441d8761')
assert actual['independent_review_source.py']['sha256']==r['analysis_source_sha256']
result=dict(status='all706_inventory_files564_git_sources_and_native_review_bytes_verified',
    archive_sha256=digest,bytes=ARCHIVE.stat().st_size,files=706,source_files_verified=564,
    source_commit=m['source_commit'],manifest_sha256=r['manifest_sha256'],
    review_sha256=actual['independent_review.json']['sha256'],
    all_inventory_hashes_verified=True,all_frozen_source_bytes_match_git_blobs=True,
    raw_gate_recomputation_local_pending=True,materialized_run=str(run),
    accepted=False,hardware_qualified=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
out=Path(__file__).with_suffix('.json')
with out.open('x',encoding='utf-8') as stream:
    json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
