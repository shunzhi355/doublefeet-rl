import torch
from tools.capture_actor_inputs import PolicyCapture


def test_capture_preserves_call_identity_rng_and_snapshots_pre_step_buffers():
    obs = {'policy':torch.arange(540,dtype=torch.float32).reshape(2,270)}
    result = torch.ones(2,10)
    calls = []

    def policy(actual):
        assert actual is obs
        calls.append(actual)
        return result

    capture = PolicyCapture(policy)
    rng = torch.get_rng_state().clone()
    assert capture(obs) is result
    assert len(calls)==1 and torch.equal(torch.get_rng_state(),rng)
    obs['policy'].zero_()
    result.zero_()
    assert capture.inputs[0][1,0]==270
    assert torch.equal(capture.outputs[0],torch.ones(2,10))


def test_capture_rejects_wrong_input_contract_before_invoking_policy():
    import pytest

    def policy(_):
        raise AssertionError('Invalid inputs must never invoke the native policy')

    capture = PolicyCapture(policy)
    with pytest.raises(ValueError,match='native270'):
        capture({'policy':torch.zeros(1,220)})


def test_capture_delegates_original_policy_reset_exactly_once_with_same_arguments():
    marker = object()
    mask = torch.tensor([False,True])

    class Policy:
        def __init__(self):
            self.calls = []

        def reset(self,done,**kwargs):
            self.calls.append((done,kwargs))
            return marker

    policy = Policy()
    capture = PolicyCapture(policy)
    assert capture.reset(mask,hidden_state=None) is marker
    assert len(policy.calls)==1 and policy.calls[0][0] is mask
    assert policy.calls[0][1]=={'hidden_state':None}
    assert not capture.inputs and not capture.outputs
