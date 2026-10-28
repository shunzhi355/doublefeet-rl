"""Finite-payload continuation retains old objectives, gates, and all fixed regressions."""

from pathlib import Path

import pytest
from tools.train_distributed_payload import development_cases, setup, validate_review
from tools.train_robustness import training_setup


def test_only_asset_and_seed_change_from_reviewed_v7_training_setup():
    usd = Path("/tmp/estimates/centered_full_box.usd")
    seed, settings = setup(usd)
    _, reference = training_setup("soft_landing_matched_control", usd)
    assert seed == 119 and settings[: len(reference)] == reference
    assert "agent.algorithm.learning_rate=0.000015" in settings
    assert "agent.actor.distribution_cfg.std_range=[0.03,0.03]" in settings
    assert not any("soft_landing" in value for value in settings)


def test_192_development_starts_have_no_duplicated_full_box_mixed_cases_or_reserved_seeds():
    basic, extended = development_cases(Path("/tmp/estimates"))
    assert len(basic) == 4 and len(extended) == 10
    assert sum(c["num_envs"] for c in basic + extended) == 192
    signatures = [(c["task"], c["seed"], tuple(c["overrides"])) for c in basic + extended]
    assert len(set(signatures)) == 14
    assert all(c["seed"] < 3500 for c in basic + extended)
    assert {c["name"] for c in basic} == {
        "mixed_walk",
        "nominal_walk",
        "mixed_line",
        "nominal_line",
    }


def test_partial_or_qualified_or_different_contrast_cannot_authorize_continuation():
    for value in ({}, {"status": "completed_all168_original_starts_recomputed", "attempts": 56}):
        with pytest.raises((KeyError, AssertionError)):
            validate_review(value)
