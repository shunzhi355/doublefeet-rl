"""Completed exposed79 walking reports only; preserve all failures, no training."""
import collections
import json
from pathlib import Path
import sys

ROOT = Path('/home/up70/dog/doublefeet-rl-robust')
RUN = ROOT/'outputs/robust79_long_history50_20261029'
sys.path[:0] = [str(RUN/'frozen/src'),str(RUN/'frozen')]
import torch
from tools.review_motion_scores import load_trace,recompute
from tools.train_payload import sha

torch.set_num_threads(1)
m = json.loads((RUN/'manifest.json').read_text())
cases = {c['name']:c for c in m['cases']}
rows = []
for name in ('after_mixed_walk','after_nominal_walk'):
    result = next(r for r in m['results'] if r['name']==name)
    report = json.loads((RUN/(name+'.json')).read_text())
    assert sha(RUN/(name+'.json'))==result['report_sha256']
    assert sha(RUN/(name+'_motion.npz'))==result['motion_sha256']
    scores,error = recompute(cases[name.removeprefix('after_')],report,
                            load_trace(RUN/(name+'_motion.npz'),report))
    rows.append(dict(name=name,passed=result['passed'],attempts=result['attempts'],
        failure_counts=dict(collections.Counter(gate for r in scores for gate in r['stage_failures'])),
        per_environment=[{key:r[key] for key in ('index','mean_speed_m_s','speed_rmse_m_s',
            'yaw_rate_rmse_rad_s','raw_clip_fraction','contact_phase_agreement',
            'feet_phase','stage_failures')} for r in scores],raw_metric_error=error))
value = dict(status='partial_exposed_reports_only',candidate_sha256=m['candidate_sha256'],
    cases=rows,accepted=False,hardware_qualified=False)
Path('/tmp/doublefeet_long79_early_walk_analysis.json').write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(value),flush=True)
