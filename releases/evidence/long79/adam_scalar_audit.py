"""Synthetic optimizer mechanism check only; not proof of79's unique failure cause."""
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
def run(step, variance):
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([p], lr=1.5e-5, betas=(.9,.999), eps=1e-8)
    optimizer.state[p] = dict(step=torch.tensor(float(step)), exp_avg=torch.zeros(1),
                              exp_avg_sq=torch.full((1,),float(variance)))
    values = []
    for _ in range(20):
        before = p.detach().clone()
        p.grad = torch.full_like(p,.1)
        optimizer.step()
        values.append(float((p.detach()-before).abs()))
    return values
path = Path('/home/up70/dog/doublefeet-rl-robust/outputs/robust79_long_history50_20261029/'
            'frozen/outputs/robust_inputs/parent68_critic47.pt')
parent_stats = None
age = 500000
if path.exists():
    value = torch.load(path,map_location='cpu',weights_only=False)
    states = [s for s in value['optimizer_state_dict']['state'].values()
              if s['exp_avg'].shape == (128,270)]
    assert len(states)==1
    state = states[0]
    age = int(state['step'])
    variance = state['exp_avg_sq']
    parent_stats = dict(step=age,variance_min=float(variance.min()),
        variance_median=float(variance.median()),variance_max=float(variance.max()),
        positive_fraction=float((variance>0).float().mean()))
fresh, aged, seeded = run(0,0),run(age,0),run(age,.01)
print(json.dumps(dict(fresh_first=fresh[0],aged_zero_first=aged[0],
    aged_variance_seed_first=seeded[0],aged_zero_vs_fresh_first=aged[0]/fresh[0],
    maximum_first20_aged_zero_vs_fresh=max(a/b for a,b in zip(aged,fresh,strict=True)),
    parent_actor_adam_stats=parent_stats,torch_version=torch.__version__,
    fresh_updates=fresh,aged_zero_updates=aged,aged_variance_seed_updates=seeded,
    scope='Scalar constant-gradient Adam example, matching fixedLR/betas. New columns share '
          'the old first-layer scalar step counter; zero moments can enlarge early updates. '
          'This does not establish79 causality or qualify a variance-seeding remedy.')))
