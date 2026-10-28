"""Joint cohort stratification must prevent hidden material/delay/inertia confounding."""

import pytest
import torch

from doublefeet_rl.inertia_mixture import stratified_cases
from doublefeet_rl.robustness import (
    endpoint_lag_cohort,
    imu_action_lag_cohort,
    nominal_cohort,
    upper_gyro_lag_cohort,
)


def test_512_world_assignments_balanced_within_every_joint_stratum_without_rng_draws():
    nominal = nominal_cohort(512, 0.25, "cpu")
    lower = (torch.arange(512) >= 128) & (torch.arange(512) < 320)
    endpoint = lower & (torch.arange(512) % 2 == 0)
    groups = [
        nominal,
        lower,
        endpoint,
        imu_action_lag_cohort(nominal, True, True),
        endpoint_lag_cohort(nominal, True),
        upper_gyro_lag_cohort(nominal, True),
    ]
    rng = torch.get_rng_state().clone()
    cases, key = stratified_cases(groups)
    assert torch.equal(rng, torch.get_rng_state())
    assert cases.shape == (512,) and set(cases.tolist()) == {0, 1, 2}
    for stratum in torch.unique(key):
        counts = torch.bincount(cases[key == stratum], minlength=3)
        assert int(counts.max() - counts.min()) <= 1
    focused = groups[4]
    assert torch.bincount((torch.arange(512) % 3)[focused], minlength=3).min() == 0
    assert torch.bincount(cases[focused], minlength=3).min() >= 10


def test_bad_group_shape_or_dtype_rejected():
    for groups in (
        [],
        [None],
        [torch.zeros(4)],
        [torch.zeros(4, dtype=torch.bool), torch.ones(3, dtype=torch.bool)],
    ):
        with pytest.raises(ValueError):
            stratified_cases(groups)
