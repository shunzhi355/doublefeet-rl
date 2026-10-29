"""CPU native-RSL integration; no simulator or hardware is started."""

import hashlib
import importlib.metadata
import inspect
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.integration
def test_native_ppo_zero_anchor_replays_adam_and_positive_anchor_keeps_parent_frozen():
    pytest.importorskip('rsl_rl')
    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict
    from tools.learning_rate_checks import assert_exact_tree
    from tools.train_payload import sha

    from doublefeet_rl.anchored_ppo import mean_state_sha256

    root = Path(__file__).parents[1]
    old = root/'outputs/robust68_cycle_lateral_drift_weight1_20261029/manifest.json'
    if not old.exists():
        pytest.skip('Retained native68 checkpoint required for real optimizer integration')
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config
    from tools.train_distributed_payload import setup

    import doublefeet_rl.tasks  # noqa: F401

    m = json.loads(old.read_text())
    assert sha(m['candidate'])=='4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'
    parent = torch.load(m['candidate'],map_location='cpu',weights_only=False)
    actual_source = Path(inspect.getfile(PPO)).read_bytes()
    assert hashlib.sha256(actual_source).hexdigest()==(
        '022a37a1f75102ae7529edc52288ca9dde76fd2c78939e56d54cc1529c500352')
    assets = root/'outputs/robust86_force_only_control_20261029/frozen/outputs/payload63_estimates'
    _,settings = setup(assets/'centered_full_box.usd')
    _,agent = resolve_task_config('DoubleFeet-ParentAnchoredRealForceWalk-v17',
        'rsl_rl_cfg_entry_point',overrides=['physics=newton_mjwarp',*settings])
    agent = handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'))
    cfg = agent.to_dict()
    cfg.update(multi_gpu=None,torch_compile_mode=None,num_steps_per_env=8)
    env = SimpleNamespace(num_envs=8,num_actions=10)
    env.unwrapped = env
    sample = TensorDict(dict(policy=torch.zeros(8,270),critic=torch.zeros(8,47)),batch_size=[8])
    algorithms = []
    for coefficient in (None,0.,.05):
        config = deepcopy(cfg)
        if coefficient is None:
            config['algorithm'].pop('parent_anchor_coefficient')
            config['algorithm'].pop('parent_anchor_std')
            config['algorithm']['class_name']='rsl_rl.algorithms:PPO'
        else:
            config['algorithm']['parent_anchor_coefficient']=coefficient
        algorithm = PPO.construct_algorithm(sample,env,config,'cpu')
        algorithm.load(deepcopy(parent),None,True)
        for key,value in algorithm.save().items():
            if key in parent:
                assert_exact_tree(value,parent[key])
        algorithms.append(algorithm)

    def update(algorithm,seed):
        torch.manual_seed(seed)
        obs = sample.clone()
        for _ in range(8):
            action = algorithm.act(obs)
            obs = TensorDict(dict(policy=torch.randn(8,270)*.1,critic=torch.randn(8,47)*.1),
                             batch_size=[8])
            algorithm.process_env_step(obs,-action.square().mean(-1),
                                       torch.zeros(8,dtype=torch.long),{})
        algorithm.compute_returns(obs)
        torch.manual_seed(seed+100)
        return algorithm.update()

    for step in range(2):
        for algorithm in algorithms:
            update(algorithm,7100+step)
        normal,zero = (algorithm.save() for algorithm in algorithms[:2])
        for key,value in normal.items():
            assert_exact_tree(value,zero[key])
    for algorithm in algorithms[1:]:
        anchor = algorithm.parent_anchor
        expected = {name.removeprefix('mlp.'):value
                    for name,value in parent['actor_state_dict'].items() if name.startswith('mlp.')}
        assert_exact_tree(expected,dict(anchor.teacher.state_dict()))
        assert algorithm.parent_mean_sha256==mean_state_sha256(expected)
        assert anchor.applied==20 and anchor.forward_calls==40
        assert algorithm.save()['parent_anchor_audit']['updates']==2
        assert all(p.grad is None for p in anchor.teacher.parameters())
        assert 'zero_grad' not in algorithm.optimizer.__dict__
    assert algorithms[2].parent_anchor.mean_normalized_mse>0
