"""One opt-in training-sampling audit; no checkpoint, environment or mean-policy edits."""

import copy

import torch

from tools.learning_rate_checks import assert_exact_tree


def validate_exploration03_config(cfg):
    if (
        cfg.std_type != "scalar"
        or list(cfg.std_range) != [0.03, 0.03]
        or cfg.learn_std is not False
    ):
        raise ValueError("Require scalar fixed0.03 range with learn_std=False")


def validate_exploration03_tensors(parameter, effective, mean):
    """Stored parameter and effective sampling noise are deliberately distinct."""
    if (
        parameter.shape != (10,)
        or parameter.requires_grad
        or not torch.equal(parameter, torch.full_like(parameter, 0.04))
    ):
        raise ValueError("Preserve all10 nonlearned stored0.04 parameters")
    if mean.shape != (512, 10) or not torch.isfinite(mean).all():
        raise ValueError("Require complete finite512x10 native inference output")
    if (
        effective.shape != mean.shape
        or effective.dtype != mean.dtype
        or not torch.equal(effective, torch.full_like(mean, 0.03))
    ):
        raise ValueError("Actual native sampling std must be0.03 at all512x10 entries")


def audit_native_exploration03(actor, cfg, mean):
    from rsl_rl.modules.distribution import GaussianDistribution

    validate_exploration03_config(cfg)
    distribution = actor.get_submodule("distribution")
    if (
        not isinstance(distribution, GaussianDistribution)
        or distribution.std_type != "scalar"
        or list(distribution.std_range) != [0.03, 0.03]
    ):
        raise ValueError("Require native scalar Gaussian with actual0.03 range")
    weights = copy.deepcopy(actor.state_dict())
    protected_mean = mean.clone()
    cached = distribution._distribution
    try:
        # Deterministic update only: no sample, environment step or RNG draw.
        distribution.update(mean)
        validate_exploration03_tensors(distribution.std_param, distribution.std, mean)
        assert torch.equal(distribution.mean, protected_mean)
        assert torch.equal(distribution.deterministic_output(mean), protected_mean)
    finally:
        distribution._distribution = cached
    assert distribution._distribution is cached
    assert torch.equal(mean, protected_mean)
    assert_exact_tree(weights, actor.state_dict())
    return dict(
        effective_training_std=0.03,
        stored_std_parameter=0.04,
        configured_range=[0.03, 0.03],
        learn_std=False,
        native_entries_checked=5120,
        mean_parameters_unchanged=True,
        input_mean_unchanged=True,
        cache_restored=True,
        no_sampling_or_environment_step=True,
        checkpoint_derivation=False,
        optimizer_reset=False,
        changes_physical_randomization=False,
        hardware_qualified=False,
    )
