"""Evaluate parent51 on the exact exposed512-env auxiliary52 domain; never train.

This is a diagnostic control, not a new qualification or a claim of exact full
initial-state pairing. All512 outcomes are retained, including new failures.
"""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from doublefeet_rl.evaluation import stage_failures
from tools.finish_robust_evaluation52 import MODEL_SHA, evaluation_command
from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source

REPAIR_SHA = "bfe08182ffc75d0ccace86cfa1a472d583965e07bb0d1aff0b66a3ad9287b979"
REPORT_SHA = "2fba2235fea7437e579304ee7e5d72ada17ea1b3fbeae4db20148d51503bfcbb"
PARENT_MANIFEST_SHA = "06dcd9a740622075e2719f1fe69f9f2b4a5901f90a8ce19d6f0712dd5fd75eef"
PARENT_SHA = "598282fb62e463b182da780bf2d72be85f9187368ab6dcd5d45dd4bc09d07799"


def control_case(original, usd):
    if (original["num_envs"], original["seconds"], original["seed"]) != (512, 30, 212):
        raise ValueError("Require exact512-env exposed auxiliary case")
    if "env.upper_gyro_lag_half_focus=True" not in original["overrides"]:
        raise ValueError("Preserve the original half-focus curriculum")
    result = copy.deepcopy(original)
    asset_key = "env.scene.robot.spawn.usd_path="
    if sum(s.startswith(asset_key) for s in original["overrides"]) != 1:
        raise ValueError("Require exactly one explicit payload asset")
    result["overrides"] = [asset_key + str(usd) if s.startswith(asset_key) else s
                           for s in original["overrides"]]
    return result


def validate_auxiliary(case, report, checkpoint):
    expected = dict(task=case["task"], seed=case["seed"], requested_seconds=case["seconds"],
                    num_envs=case["num_envs"], overrides=case["overrides"],
                    checkpoint=str(checkpoint), observations_corruption=False,
                    policy_deterministic=True)
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Auxiliary control provenance mismatch")
    assert len(report["per_environment"]) == case["num_envs"]
    assert len(report["first_episode_failures"]) == case["num_envs"]
    assert len(report["first_episode_seconds"]) == case["num_envs"]
    assert [e["index"] for e in report["per_environment"]] == list(range(case["num_envs"]))
    for e in report["per_environment"]:
        i = e["index"]
        failures, seconds = report["first_episode_failures"][i], report["first_episode_seconds"][i]
        if e["stage_failures"] == ["no_samples"]:
            assert failures and seconds <= 1.01
        else:
            assert e["stage_failures"] == stage_failures(e, survived=not failures, seconds=seconds)
    return passed_starts(case, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    reference_run = root / "outputs/robust52_evaluation_repair_20261026"
    rp = reference_run / "manifest.json"
    report_path = reference_run / "auxiliary_training_domain_smoke.json"
    pp = root / "outputs/robust51_upper_gyro_small_step_20261026/manifest.json"
    assert sha(rp) == REPAIR_SHA and sha(report_path) == REPORT_SHA
    assert sha(pp) == PARENT_MANIFEST_SHA
    reference, parent, report52 = (json.loads(p.read_text()) for p in (rp, pp, report_path))
    assert reference["status"] == parent["status"] == "awaiting_analysis"
    assert sha(reference["candidate"]) == reference["candidate_sha256"] == MODEL_SHA
    assert sha(parent["candidate"]) == parent["candidate_sha256"] == PARENT_SHA
    original_case = reference["auxiliary_case"]
    assert validate_auxiliary(original_case, report52, reference["candidate"]) == 510
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    unchanged = reference["formal_code_hashes_unchanged"]
    assert all(sha(frozen / p) == h for p, h in unchanged.items())
    model = frozen / "outputs/robust_inputs/control_candidate51.pt"
    shutil.copy2(parent["candidate"], model)
    assert sha(model) == PARENT_SHA
    for path, name in ((rp, "reference52_manifest.json"), (pp, "parent51_manifest.json"),
                       (report_path, "reference52_auxiliary.json")):
        shutil.copy2(path, output / name)
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == sha(reference_run / "frozen/outputs/robust_inputs/base_plus1kg.usd")
    case = control_case(original_case, usd)
    path = output / "parent51_auxiliary.json"
    command = evaluation_command(sys.executable, case, model, path, noise=False)
    manifest = dict(status="evaluating", candidate=str(model), candidate_sha256=PARENT_SHA,
                    reference52_sha256=MODEL_SHA, reference_manifest_sha256=REPAIR_SHA,
                    reference_report_sha256=REPORT_SHA, parent_manifest_sha256=PARENT_MANIFEST_SHA,
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, unchanged_evaluation_source_hashes=unchanged,
                    case=case, current_command=command, results=[], no_training=True,
                    scope="Exposed512-env auxiliary seed212/noiseOFF; parent51 control compared "
                          "with preserved52 report. Same recorded actual domain required, "
                          "not exact full-state/RNG pairing, independent qualification or causal "
                          "attribution of training profile (training seeds differ).",
                    accepted=False, hardware_qualified=False, recovery_enabled=False)

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        with path.with_suffix(".log").open("x", encoding="utf-8") as stream:
            subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        report51 = json.loads(path.read_text())
        count = validate_auxiliary(case, report51, model)
        assert report51["initial_domain"] == report52["initial_domain"]
        pairs = [dict(env=a["index"], parent51=a, candidate52=b) for a, b in
                 zip(report51["per_environment"], report52["per_environment"], strict=True)]
        comparison = dict(actual_domain_identical=True, exact_full_state_pairing_claimed=False,
                          parent51_passed=count, candidate52_passed=510, attempts=512,
                          parent51_survivors=report51["survivors"],
                          candidate52_survivors=report52["survivors"], pairs=pairs,
                          scope=manifest["scope"], accepted=False)
        comparison_path = output / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        manifest["results"] = [dict(name="parent51_auxiliary", passed=count, attempts=512,
                                    report_sha256=sha(path))]
        manifest["comparison_sha256"] = sha(comparison_path)
        assert sha(rp) == REPAIR_SHA and sha(report_path) == REPORT_SHA
        assert sha(pp) == PARENT_MANIFEST_SHA and sha(model) == PARENT_SHA
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
