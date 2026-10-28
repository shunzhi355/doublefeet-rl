"""New physical assets require explicit completed candidate/raw-score provenance."""

import pytest
from tools.diagnose_robustness import validate_finite_payload


def test_wrong_checkpoint_asset_or_incomplete_raw_review_is_rejected():
    review = dict(
        status="terminal600_updates_and_all192_development_starts_recomputed",
        attempts=192,
        all208_raw_metric_records_recomputed=True,
        original_gate_decisions_exact=True,
        candidate_sha256="MODEL",
        payload_sha256="ASSET",
        accepted=False,
        hardware_qualified=False,
    )
    validate_finite_payload(review, "MODEL", "ASSET")
    for patch in (
        {"candidate_sha256": "other"},
        {"payload_sha256": "other"},
        {"attempts": 48},
        {"all208_raw_metric_records_recomputed": False},
        {"original_gate_decisions_exact": False},
        {"accepted": True},
    ):
        with pytest.raises(ValueError):
            validate_finite_payload(review | patch, "MODEL", "ASSET")
