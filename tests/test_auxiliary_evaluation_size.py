import sys

import pytest
from tools.train_robustness import auxiliary_evaluation_size


def test_half_focus_auxiliary_smoke_keeps_exact512cohort_not_formal_case_sizes():
    assert auxiliary_evaluation_size('half_gyro_small_step') == 512
    for profile in ('upper_gyro_small_step', 'endpoint_lag_small_step', 'stage1'):
        assert auxiliary_evaluation_size(profile) == 16


def test_iteration_cli_rejects_unsupported_auxiliary_size_before_filesystem(monkeypatch):
    from tools.train_iteration import main

    monkeypatch.setattr(sys, 'argv', ['train_iteration', '--name', 'never_runs',
                                   '--eval-num-envs', '17'])
    with pytest.raises(SystemExit):
        main()
