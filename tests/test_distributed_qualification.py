"""New asset qualification cannot skip regressions or alter the old reserved plan."""

import copy
import json
import sys
from pathlib import Path

import pytest
from tools.distributed_qualification import (
    distributed_plan,
    validate_complete_review,
    verify_readiness,
)
from tools.qualify_robustness import holdout_plan, main
from tools.train_distributed_payload import development_cases
from tools.train_payload import sha

from doublefeet_rl.inertia_mixture import CASE_NAMES


def test_three_assets_retain_all_original_cases_gates_and_paired_seeds_without_claims(tmp_path):
    expanded = distributed_plan(tmp_path, holdout_plan, seed_block=3600)
    assert len(expanded) == 114 and sum(c["num_envs"] for c in expanded) == 1248
    assert len({c["name"] for c in expanded}) == 114
    for asset in CASE_NAMES:
        actual = [c for c in expanded if c["payload_case"] == asset]
        original = holdout_plan(tmp_path / (asset + ".usd"), memory=True, seed_block=3600)
        assert len(actual) == len(original) == 38
        for before, after in zip(original, actual, strict=True):
            assert after == before | {"name": asset + "__" + before["name"],
                                      "payload_case": asset, "original_case_name": before["name"]}
        assert sum(c["seconds"] == 600 for c in actual) == 2
        assert sum(c["num_envs"] for c in actual) == 416
    assert len({c["seed"] for c in expanded}) == 38  # paired across physical hypotheses
    assert not list(tmp_path.iterdir())
    for block in (3500, 3700, True, 3600.):
        with pytest.raises(ValueError):
            distributed_plan(tmp_path, holdout_plan, seed_block=block)


def ready_summary():
    development = dict(status="awaiting_analysis",
                       observation_contract="v5_requested_action_memory_270",
                       candidate_sha256="MODEL", results=[
                           dict(name="after_"+str(i), passed=16, attempts=16, survivors=16)
                           for i in range(12)])
    review = dict(status="terminal600_updates_and_all192_development_starts_recomputed",
                  candidate_sha256="MODEL", passed=192, attempts=192, survivors=192,
                  all208_raw_metric_records_recomputed=True, original_gate_decisions_exact=True,
                  accepted=False, hardware_qualified=False,
                  auxiliary=dict(passed=512, attempts=512, survivors=512))
    return development, review


def test_summary_cannot_hide_extended_or_auxiliary_failure_before_claim():
    development, review = ready_summary()
    validate_complete_review(development, review, "MODEL")
    failed_extended = copy.deepcopy(development)
    failed_extended["results"][-1]["passed"] = 15
    with pytest.raises(ValueError, match="Extended"):
        validate_complete_review(failed_extended, review, "MODEL")
    for patch in ({"passed": 191}, {"survivors": 191}, {"candidate_sha256": "other"},
                  {"all208_raw_metric_records_recomputed": False},
                  {"original_gate_decisions_exact": False}, {"accepted": True}):
        with pytest.raises(ValueError):
            validate_complete_review(development, review | patch, "MODEL")
    with pytest.raises(ValueError, match="512 auxiliary"):
        validate_complete_review(development, review | {
            "auxiliary": dict(passed=511, attempts=512, survivors=512)}, "MODEL")


def test_incomplete_asset_arguments_rejected_before_any_file_access(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qualify", "--development-manifest", "unused",
                                     "--checkpoint", "unused", "--name", "never_runs",
                                     "--distributed-payload-set", str(Path("unused"))])
    with pytest.raises(SystemExit):
        main()


def test_changed_raw_trace_rejected_even_if_every_summary_still_green(tmp_path):
    run = tmp_path / "reviewed"
    assets = run / "frozen/outputs/payload63_estimates"
    assets.mkdir(parents=True)
    model = run / "model.pt"
    model.write_bytes(b"fixture: checksum only; never loaded as a policy")
    source = run / "frozen/fixture.py"
    source.write_bytes(b"fixture source receipt")
    basic, extended = development_cases(assets)
    results = []
    for name, case in [("before_mixed_walk", basic[0]), *[
        ("after_" + c["name"], c) for c in basic], *[
        ("after_extended_" + c["name"], c) for c in extended]]:
        report, motion = run / (name + ".json"), run / (name + "_motion.npz")
        report.write_bytes(b"fixture receipt; no simulation or metric recomputation")
        motion.write_bytes(b"fixture trace integrity only")
        results.append(dict(name=name, passed=case["num_envs"], attempts=case["num_envs"],
                            survivors=case["num_envs"], report_sha256=sha(report),
                            motion_sha256=sha(motion)))
    development, review = ready_summary()
    development.update(candidate=str(model), candidate_sha256=sha(model), cases=basic,
                       extended_cases=extended, results=results,
                       source_hashes={"fixture.py": sha(source)})
    manifest = run / "manifest.json"
    manifest.write_text(json.dumps(development))
    review.update(candidate_sha256=sha(model), manifest_sha256=sha(manifest), reviewed=results,
                  source_files_verified=1)
    review_path = run / "review.json"
    review_path.write_text(json.dumps(review))
    digest = sha(review_path)
    (run / "after_mixed_walk_motion.npz").write_bytes(b"altered after review")
    with pytest.raises(ValueError, match="metric/trace bytes changed"):
        verify_readiness(manifest, review_path, digest, assets)
    assert not (tmp_path / "outputs/robust_holdout_3600_claim.json").exists()
