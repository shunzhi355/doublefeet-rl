import copy
import json

import pytest
from tools.control_repeatability import compare_control, load_review
from tools.train_payload import sha


def fixture():
    case = {"task": "DoubleFeet-MemoryRobustWalk-v5", "num_envs": 2, "seconds": 30}
    report = {
        "task": case["task"],
        "seed": 3301,
        "num_envs": 2,
        "requested_seconds": 30,
        "observations_corruption": True,
        "policy_deterministic": True,
        "initial_domain": {"friction": [0.7, 0.9]},
        "survivors": 2,
        "first_episode_failures": [[], []],
        "first_episode_seconds": [30, 30],
        "target_rate_pass": True,
        "yaw_rate_rmse_rad_s": 0.05,
        "feet_phase": [
            dict(swing_clear_fraction=0.6, swing_unloaded_fraction=0.8, stance_loaded_fraction=0.9)
        ]
        * 2,
        "per_environment": [{"index": 0, "stage_failures": []}, {"index": 1, "stage_failures": []}],
    }
    review = {
        "observed_pass_counts": [1, 2],
        "aggregate_absolute_tolerances": {"yaw_rate_rmse_rad_s": 0.001},
        "foot_fraction_absolute_tolerance": 0.01,
        "allowed_failure_variations": {"1": ["yaw_rate_rmse_rad_s"]},
    }
    return case, report, review


def test_control_review_preserves_failed_count_and_does_not_promote():
    case, original, review = fixture()
    changed = copy.deepcopy(original)
    changed["per_environment"][1]["stage_failures"] = ["yaw_rate_rmse_rad_s"]
    assert compare_control(case, changed, original, review) == 1
    assert changed["per_environment"][1]["stage_failures"] == ["yaw_rate_rmse_rad_s"]


@pytest.mark.parametrize("change", ["domain", "survival", "numeric", "foot", "gate", "nan"])
def test_control_review_rejects_unreviewed_differences(change):
    case, original, review = fixture()
    changed = copy.deepcopy(original)
    if change == "domain":
        changed["initial_domain"]["friction"][0] = 0.8
    elif change == "survival":
        changed["survivors"] = 1
    elif change == "numeric":
        changed["yaw_rate_rmse_rad_s"] += 0.002
    elif change == "nan":
        changed["yaw_rate_rmse_rad_s"] = float("nan")
    elif change == "foot":
        changed["feet_phase"][0]["stance_loaded_fraction"] -= 0.02
    else:
        changed["per_environment"][0]["stage_failures"] = ["swing_clear_fraction"]
    with pytest.raises(ValueError):
        compare_control(case, changed, original, review)


def test_control_review_rejects_wrong_parent_and_tampered_audit(tmp_path):
    parent_path = tmp_path / "parent.json"
    parent_path.write_text("{}")
    path = tmp_path / "review.json"
    review = {
        "purpose": "development_control_repeatability_only",
        "parent_manifest_sha256": sha(parent_path),
        "candidate_sha256": "checked",
        "audit_manifest": "audit.json",
        "audit_manifest_sha256": "bad_digest",
    }
    path.write_text(json.dumps(review))
    with pytest.raises(ValueError, match="parent"):
        load_review(tmp_path, path, parent_path, {"candidate_sha256": "different"})
    (tmp_path / "audit.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        load_review(tmp_path, path, parent_path, {"candidate_sha256": "checked"})
