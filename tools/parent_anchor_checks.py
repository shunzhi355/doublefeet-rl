"""Independently derive the frozen teacher digest from the retained parent weights."""

from doublefeet_rl.parent_anchor import mean_state_sha256


def verify_parent_anchor(audit, parent, updates):
    expected = {name.removeprefix('mlp.'):value
                for name,value in parent['actor_state_dict'].items() if name.startswith('mlp.')}
    assert audit==dict(updates=updates,minibatch_gradient_accumulations=20*updates,
        parent_mean_sha256=mean_state_sha256(expected),coefficient=.05,std=.03,
        teacher_unchanged=True,training_only=True)
    return audit
