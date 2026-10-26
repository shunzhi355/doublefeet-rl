"""Read-only-training parent51 control on round54's exposed auxiliary seed213.

Runs one512-environment evaluation, not PPO. Requires every recorded initial
physical-domain field to match, but does not claim full-state/RNG replay.
"""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.compare_auxiliary52 import PARENT_MANIFEST_SHA, PARENT_SHA, validate_auxiliary
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

RUN = "robust54_upper_gyro_rehearsal_small_step_20261027"
SOURCE = "0dce5304a40040f9e89d3f4ae4bd105e2cf6f708"
MANIFEST_SHA = "8b511bad490e0796690db0477bc81e89674e6b0ab81dca6767a4eb1c2831c752"
REPORT_SHA = "18b69fe98beeb2f2d4e54d7f6ba47521ae9a90ab27f7a555666e69de510d6b13"
MODEL_SHA = "bff67e8cce865c1ae51559caa28099ed7829303b7d49499cde6d323c06aa06e1"


def control_case(original, usd):
    if (original["task"], original["num_envs"], original["seconds"], original["seed"]) != (
            "DoubleFeet-AlignedMemoryWalk-v6", 512, 30, 213):
        raise ValueError("Require exact exposed54 auxiliary512/30s/seed213 task")
    result = copy.deepcopy(original)
    asset_key = "env.scene.robot.spawn.usd_path="
    if sum(s.startswith(asset_key) for s in original["overrides"]) != 1:
        raise ValueError("Require exactly one explicit payload asset")
    result["overrides"] = [asset_key + str(usd) if s.startswith(asset_key) else s
                           for s in original["overrides"]]
    _, setup = training_setup("upper_gyro_rehearsal_small_step", usd)
    expected = [s for s in [*setup, *policy_noise_overrides(2)] if s.startswith("env.")]
    if result["overrides"] != expected:
        raise ValueError("Preserve every original54 environment override, not just gyro flags")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    reference_run = root / "outputs" / RUN
    rp = reference_run / "manifest.json"
    report_path = reference_run / "frozen/outputs/iterations" / RUN / "evaluation.json"
    pp = root / "outputs/robust51_upper_gyro_small_step_20261026/manifest.json"
    assert sha(rp) == MANIFEST_SHA and sha(report_path) == REPORT_SHA
    assert sha(pp) == PARENT_MANIFEST_SHA
    reference, parent, report54 = (json.loads(p.read_text()) for p in (rp, pp, report_path))
    assert reference["status"] == parent["status"] == "awaiting_analysis"
    assert reference["source_commit"] == SOURCE
    assert sha(reference["candidate"]) == reference["candidate_sha256"] == MODEL_SHA
    assert sha(parent["candidate"]) == parent["candidate_sha256"] == PARENT_SHA
    original_case = dict(name="auxiliary_training_domain", task=reference["training_task"],
                         num_envs=512, seconds=30, seed=213,
                         overrides=[s for s in reference["training_overrides"]
                                    if s.startswith("env.")])
    assert validate_auxiliary(original_case, report54, reference["candidate"]) == 508
    unchanged = reference["source_hashes"]
    assert len(unchanged) == 292
    assert all(sha(Path(reference["frozen_root"]) / p) == h for p, h in unchanged.items())
    # Only added review/control files are allowed; every pre-existing frozen file stays exact.
    assert all(sha(root / p) == h for p, h in unchanged.items())
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assert all(sha(frozen / p) == h for p, h in unchanged.items())
    model = frozen / "outputs/robust_inputs/control_candidate51.pt"
    shutil.copy2(parent["candidate"], model)
    assert sha(model) == PARENT_SHA
    for path, name in ((rp, "reference54_manifest.json"), (pp, "parent51_manifest.json"),
                       (report_path, "reference54_auxiliary.json")):
        shutil.copy2(path, output / name)
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == sha(reference_run / "frozen/outputs/robust_inputs/base_plus1kg.usd")
    case = control_case(original_case, usd)
    path = output / "parent51_auxiliary.json"
    command = evaluation_command(sys.executable, case, model, path, noise=False)
    manifest = dict(status="evaluating", candidate=str(model), candidate_sha256=PARENT_SHA,
                    reference54_sha256=MODEL_SHA, reference_manifest_sha256=MANIFEST_SHA,
                    reference_report_sha256=REPORT_SHA, parent_manifest_sha256=PARENT_MANIFEST_SHA,
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, unchanged_reference_source_hashes=unchanged,
                    case=case, current_command=command, results=[], no_training=True,
                    scope="Exposed512-env auxiliary seed213/noiseOFF; parent51 versus final54. "
                          "Every recorded actual domain field must match. Not full initial-state/"
                          "RNG pairing, independent qualification or causal seed attribution.",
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
        assert report51["initial_domain"] == report54["initial_domain"]
        pairs = [dict(env=a["index"], parent51=a, candidate54=b) for a, b in
                 zip(report51["per_environment"], report54["per_environment"], strict=True)]
        comparison = dict(actual_domain_identical=True, exact_full_state_pairing_claimed=False,
                          parent51_passed=count, candidate54_passed=508, attempts=512,
                          parent51_survivors=report51["survivors"],
                          candidate54_survivors=report54["survivors"], pairs=pairs,
                          scope=manifest["scope"], accepted=False)
        comparison_path = output / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        manifest["results"] = [dict(name="parent51_auxiliary", passed=count, attempts=512,
                                    report_sha256=sha(path))]
        manifest["comparison_sha256"] = sha(comparison_path)
        assert sha(rp) == MANIFEST_SHA and sha(report_path) == REPORT_SHA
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
