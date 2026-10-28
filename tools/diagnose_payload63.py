"""Same fixed policy on estimated payload distributions; bounded diagnostic, never training."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.audit_loading62 import POLICIES
from tools.diagnose_robustness import evaluation_command
from tools.preflight_payload63 import distribution_cases
from tools.preflight_payload64_mass import verify_mass_preflight
from tools.refine_payload import assess, overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source


def diagnostic_cases(asset_directory, *, mixed=False):
    cases = []
    for spec in distribution_cases():
        if mixed and spec["name"] == "centered_point":
            continue
        usd = Path(asset_directory) / (spec["name"] + ".usd")
        for label, seed, seconds, yaw in [
            ("straight", 3347, 30, 0.0),
            ("positive_turn", 3349, 30, 0.08),
            ("negative_turn", 3350, 30, -0.08),
            ("line", 2011, 150, None),
        ]:
            line = label == "line"
            cases.append(
                dict(
                    name=spec["name"] + "_" + label,
                    distribution=spec["name"],
                    condition=label,
                    group="mixed_payload_distribution" if mixed else "nominal_payload_distribution",
                    seed=(3301 if label == "straight" else 3311 if line else seed)
                    if mixed
                    else seed,
                    seconds=seconds,
                    num_envs=16 if mixed and not line else 8,
                    minimum_laps=1 if line else 0,
                    task=(
                        "DoubleFeet-MemoryRobustLineFollow-v5"
                        if line
                        else "DoubleFeet-MemoryRobustWalk-v5"
                    )
                    if mixed
                    else (
                        "DoubleFeet-MemoryLineFollow-v5"
                        if line
                        else "DoubleFeet-MemoryCommandWalk-v5"
                    ),
                    overrides=overrides(
                        usd,
                        2.5,
                        line=line,
                        yaw=yaw,
                        overflow_weight=200,
                        far_consistency_gate=0.35 if line else None,
                        direction_filter=line,
                    )
                    + (policy_noise_overrides(2) if mixed else []),
                )
            )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--preflight-review", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--native-test-log", type=Path, required=True)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--nominal-review", type=Path)
    parser.add_argument("--nominal-review-sha256")
    parser.add_argument("--mass-preflight", type=Path)
    parser.add_argument("--mass-preflight-sha256")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("New explicit safe run name required")
    assert sha(args.preflight_review) == args.review_sha256
    review = json.loads(args.preflight_review.read_text())
    assert review["status"] == "all_four_construction_preflights_reviewed"
    assert review["all_four_initial_and_final_full_inertia_tensors_verified"]
    assert review["all6000_physics_samples_recomputed"] and not review["accepted"]
    assert review["next_step"] == "bounded_nominal_policy61_distribution_contrast_not_training"
    preflight = args.preflight_review.resolve().parent
    original_manifest = json.loads((preflight / "manifest.json").read_text())
    assert sha(preflight / "manifest.json") == review["manifest_sha256"]
    assert original_manifest["status"] == "awaiting_analysis"
    root = Path(__file__).resolve().parents[1]
    if args.mixed:
        assert args.nominal_review and args.nominal_review_sha256
        assert sha(args.nominal_review) == args.nominal_review_sha256
        nominal = json.loads(args.nominal_review.read_text())
        assert nominal["status"] == "completed_all128_original_starts_recomputed"
        assert nominal["attempts"] == 128 and nominal["original_gate_failures_exact"]
        assert args.mass_preflight and args.mass_preflight_sha256
        assert sha(args.mass_preflight) == args.mass_preflight_sha256
        mass_review = verify_mass_preflight(args.mass_preflight, review)
    else:
        assert not any(
            (
                args.nominal_review,
                args.nominal_review_sha256,
                args.mass_preflight,
                args.mass_preflight_sha256,
            )
        )
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    assert [c["name"] for c in review["cases"]] == [c["name"] for c in distribution_cases()]
    reference_run, reference_manifest_sha, policy_sha = POLICIES["61"]
    parent_path = root / "outputs" / reference_run / "manifest.json"
    assert sha(parent_path) == reference_manifest_sha
    parent = json.loads(parent_path.read_text())
    assert parent["status"] == "awaiting_analysis" and sha(parent["candidate"]) == policy_sha
    test_log = args.native_test_log.read_text()
    assert " passed" in test_log and " failed" not in test_log and "ERROR " not in test_log
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    asset_dir = frozen / "outputs/payload63_estimates"
    asset_dir.mkdir()
    for row in review["cases"]:
        for suffix, key in ((".usd", "payload_sha256"), (".json", "metadata_sha256")):
            source = preflight / "frozen/outputs/payload63_estimates" / (row["name"] + suffix)
            assert sha(source) == row[key]
            shutil.copy2(source, asset_dir / source.name)
    model = frozen / "outputs/robust_inputs/payload63_reference61.pt"
    shutil.copy2(parent["candidate"], model)
    assert sha(model) == policy_sha
    shutil.copy2(parent_path, output / "reference61_manifest.json")
    shutil.copy2(args.preflight_review, output / "preflight_review.json")
    shutil.copy2(args.native_test_log, output / "native_tests.log")
    if args.mixed:
        shutil.copy2(args.nominal_review, output / "nominal_review.json")
        shutil.copy2(args.mass_preflight, output / "mass_preflight_manifest.json")
        with (output / "mass_preflight_recheck.json").open("x") as stream:
            json.dump(mass_review, stream, indent=2, allow_nan=False)
            stream.write("\n")
    manifest = dict(
        status="evaluating",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        preflight_review_sha256=args.review_sha256,
        reference_policy=str(model),
        reference_policy_sha256=policy_sha,
        cases=diagnostic_cases(asset_dir, mixed=args.mixed),
        mixed=args.mixed,
        results=[],
        no_training=True,
        no_policy_selection=True,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        independent3600_unconsumed=True,
        scope="Four predeclared estimated mass distributions x four nominal conditions. "
        "All128 original starts retained; noise ON1x, no physical-domain randomization. "
        "Same policy, command/control and original gates. Full recorded initial actor/state/RNG "
        "comparison does not imply same future trajectory or equal intended CoM/inertia. "
        "No simulated or hardware qualification, no friction calibration, no automatic retraining.",
    )
    if args.mixed:
        manifest["scope"] = (
            "Three predeclared mass distributions x four existing mixed conditions;168 starts. "
            "Original point plus centered half/full boxes. Existing friction .65..1.1, "
            "mass +/-.1kg with inertia held fixed, servo ranges, independent0/20ms delays, "
            "pushes,2x actor noise. "
            "No new parameter range or measured PLA/PVC coefficient claim. Same policy and gates. "
            "Intended CoM/inertia differ; compare all other recorded initial "
            "domain/state/actor/RNG. "
            "No training, qualification, independent holdout or automatic selection."
        )
        manifest["nominal_review_sha256"] = args.nominal_review_sha256
        manifest["mass_preflight_sha256"] = args.mass_preflight_sha256

    def save():
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    save()
    controls = {}
    try:
        for case in manifest["cases"]:
            manifest["current_job"] = case["name"]
            save()
            report_path = output / (case["name"] + ".json")
            motion_path = output / (case["name"] + "_motion.npz")
            command = evaluation_command(sys.executable, case, model, report_path)
            command += ["--initial-state-audit", "--motion-trace", str(motion_path)]
            with (output / (case["name"] + ".log")).open("x") as log:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            report = json.loads(report_path.read_text())
            result = assess(case, report, model)
            controls.setdefault(case["condition"], report)
            paired = compare_initial(controls[case["condition"]], report, {})
            # Save any unexpected initial difference; stop for review, never relabel it as paired.
            result.update(
                report_sha256=sha(report_path),
                motion_sha256=sha(motion_path),
                recorded_initial_pairing=paired,
            )
            manifest["results"].append(result)
            save()
            assert all(paired.values()), paired
        assert all(sha(frozen / n) == h for n, h in hashes.items()) and sha(model) == policy_sha
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=repr(exc))
        save()
        raise
    print(json.dumps({k: manifest[k] for k in ("status", "source_commit", "results")}))


if __name__ == "__main__":
    main()
