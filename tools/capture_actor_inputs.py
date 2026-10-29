"""Observe one existing evaluator policy call; never recompute observations."""

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path


class PolicyCapture:
    def __init__(self, policy):
        self.policy = policy
        self.inputs, self.outputs = [], []

    def __call__(self, obs):
        import torch

        value = obs['policy']
        if value.ndim != 2 or value.shape[1] != 270 or not torch.isfinite(value).all():
            raise ValueError('Only finite native270 policy observations are supported')
        before = value.detach().clone()
        output = self.policy(obs)
        if output.shape != (len(value),10) or not torch.isfinite(output).all():
            raise ValueError('Expected ten finite native deterministic actions')
        self.inputs.append(before)
        self.outputs.append(output.detach().clone())
        return output

    def reset(self, *args, **kwargs):
        return self.policy.reset(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arguments',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    argv = json.loads(args.arguments.read_text())
    assert isinstance(argv,list) and all(isinstance(v,str) for v in argv)
    assert '--motion-trace' in argv and '--checkpoint' in argv
    assert '--initial-state-audit' in argv and '--weight-transfer-probe' not in argv
    report_path = Path(argv[argv.index('--output')+1])
    motion_path = Path(argv[argv.index('--motion-trace')+1])
    assert args.output.suffix=='.npz' and not args.output.exists()
    assert args.output.parent.resolve()==report_path.parent.resolve()
    assert args.output.resolve()!=motion_path.resolve()

    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from tools.evaluate_policy import main as evaluate

    method = OnPolicyRunner.get_inference_policy
    source = inspect.getsource(method)
    captures = []

    def observed(runner,*positional,**keywords):
        assert not captures,'Exactly one native inference policy is permitted'
        capture = PolicyCapture(method(runner,*positional,**keywords))
        captures.append(capture)
        return capture

    previous = sys.argv
    try:
        OnPolicyRunner.get_inference_policy = observed
        sys.argv = ['tools.evaluate_policy',*argv]
        evaluate()
    finally:
        sys.argv = previous
        OnPolicyRunner.get_inference_policy = method
    assert len(captures)==1 and OnPolicyRunner.get_inference_policy is method
    capture = captures[0]
    cpu_rng = torch.get_rng_state().clone()
    inputs = torch.stack(capture.inputs).cpu().numpy()
    outputs = torch.stack(capture.outputs).cpu().numpy()
    with np.load(motion_path,allow_pickle=False) as raw:
        assert outputs.shape==raw['raw'].shape and np.array_equal(outputs,raw['raw'])
        post_active = raw['first_active']
        before_active = np.concatenate([np.ones_like(post_active[:1]),post_active[:-1]])
        assert inputs.shape[:2]==post_active.shape
    report = json.loads(report_path.read_text())
    metadata = dict(schema_version=1,pre_step_samples=True,
        first_active_before='Includes the input that precedes a first terminal step.',
        observations='Exact cached obs[policy] passed to the original policy, not a recomputation.',
        actions='Original policy return; all raw outputs equal the independent motion trace.',
        native_inference_method_sha256=hashlib.sha256(source.encode()).hexdigest(),
        evaluation_arguments_sha256=hashlib.sha256(args.arguments.read_bytes()).hexdigest(),
        evaluator_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        evaluator_motion_sha256=hashlib.sha256(motion_path.read_bytes()).hexdigest(),
        native_method_restored=True,no_learning=True,
        task=report['task'],checkpoint=report['checkpoint'],seed=report['seed'],
        accepted=False,hardware_qualified=False)
    arrays = dict(observations=inputs,raw=outputs,first_active_before=before_active,
        metadata_utf8=np.frombuffer(json.dumps(metadata,sort_keys=True).encode(),dtype=np.uint8))
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
    assert torch.equal(cpu_rng,torch.get_rng_state())
    print(json.dumps(dict(actor_trace=str(args.output),shape=list(inputs.shape),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        all_raw_actions_match=True,native_method_restored=True,no_learning=True)),flush=True)


if __name__=='__main__':
    main()
