"""Reviewed development-control variability, never a relaxation of acceptance gates."""

import json
import math

from tools.train_payload import passed_starts, sha


def compare_control(case, report, reference, review):
    """Require matching randomized inputs and narrowly reviewed numerical differences."""
    for key in (
        "task",
        "seed",
        "num_envs",
        "requested_seconds",
        "observations_corruption",
        "policy_deterministic",
        "initial_domain",
        "first_episode_failures",
    ):
        if report[key] != reference[key]:
            raise ValueError("Control identity changed: " + key)
    if report["survivors"] != case["num_envs"] or not report["target_rate_pass"]:
        raise ValueError("Control survival/target rate regression")
    count = passed_starts(case, report)
    if count not in review["observed_pass_counts"]:
        raise ValueError("Control outside observed repeatability counts")
    for metric, tolerance in review["aggregate_absolute_tolerances"].items():
        delta = abs(report[metric] - reference[metric])
        if not math.isfinite(delta) or delta > tolerance:
            raise ValueError("Control numerical regression: " + metric)
    for left, right in zip(report["feet_phase"], reference["feet_phase"], strict=True):
        for metric in ("swing_clear_fraction", "swing_unloaded_fraction", "stance_loaded_fraction"):
            delta = abs(left[metric] - right[metric])
            if not math.isfinite(delta) or delta > review["foot_fraction_absolute_tolerance"]:
                raise ValueError("Control foot-fraction regression")
    for row, old in zip(report["per_environment"], reference["per_environment"], strict=True):
        if row["index"] != old["index"]:
            raise ValueError("Control environment ordering changed")
        difference = set(row["stage_failures"]) ^ set(old["stage_failures"])
        allowed = set(review["allowed_failure_variations"].get(str(row["index"]), []))
        if not difference <= allowed:
            raise ValueError("Unreviewed control failure variation")
    return count  # A count of7 remains7, not promoted to8 or to a passing model.


def load_review(root, path, parent_path, parent):
    review = json.loads(path.read_text())
    if (
        review["purpose"] != "development_control_repeatability_only"
        or review["parent_manifest_sha256"] != sha(parent_path)
        or review["candidate_sha256"] != parent["candidate_sha256"]
    ):
        raise ValueError("Repeatability review does not describe this parent")
    audit_path = root / review["audit_manifest"]
    if sha(audit_path) != review["audit_manifest_sha256"]:
        raise ValueError("Repeatability audit checksum mismatch")
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "awaiting_analysis" or [r["name"] for r in audit["results"]] != [
        "old_1",
        "new_1",
        "old_2",
        "new_2",
    ]:
        raise ValueError("All four fixed repetitions are required")
    case = next(c for c in parent["cases"] if c["name"] == "mixed_walk")
    reference = json.loads((parent_path.parent / "after_mixed_walk.json").read_text())
    observed = {passed_starts(case, reference)}
    for row in audit["results"]:
        report_path = audit_path.parent / (row["name"] + ".json")
        if sha(report_path) != row["report_sha256"]:
            raise ValueError("Repeatability report checksum mismatch")
        report = json.loads(report_path.read_text())
        count = compare_control(case, report, reference, review)
        if count != row["passed"]:
            raise ValueError("Repeatability summary contradicts original report")
        observed.add(count)
    if observed != set(review["observed_pass_counts"]):
        raise ValueError("No extrapolation beyond observed control counts is permitted")
    # New task registration is opt-in. Every existing simulation/observation and
    # evaluation implementation used by the v5 control must remain byte-identical.
    for name, digest in parent["source_hashes"].items():
        if (name.startswith("src/") and name != "src/doublefeet_rl/tasks/__init__.py") or name in (
            "tools/evaluate_policy.py",
            "tools/refine_payload.py",
        ):
            if sha(root / name) != digest:
                raise ValueError("Control source changed: " + name)
    return review, reference
