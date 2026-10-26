"""Eight fixed read-only replays of exposed51/54 scenarios; never trains or promotes."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.diagnose_robustness import evaluation_command, validate_report
from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source

MODELS = {
    "51": "598282fb62e463b182da780bf2d72be85f9187368ab6dcd5d45dd4bc09d07799",
    "54": "bff67e8cce865c1ae51559caa28099ed7829303b7d49499cde6d323c06aa06e1",
}
REFERENCES = {
    "diag51_feedback_delays_20261026":
        "26936ecf318164ef670287de41a3160dc7c4aa223f97ce5d67ab4f21ffa9515a",
    "diag51_exposed_mixed_lines_20261026":
        "2ea16276558bc6ce48859cba2a080c2896141e2566dd5f7a53b9f2a04316b3c3",
    "diag54_feedback_delays_20261027":
        "35c99362f47a15241d96b1c3f1e98d3e9e900b14e5138d5ff901aec48852a0b0",
    "diag54_exposed_mixed_lines_20261027":
        "9d124d9c1036fb9519a1a4922506036835bfa1c6c76665211654ec88937e252d",
}
JOBS = (
    ("54", "feedback_q1_qd1", False), ("54", "feedback_q1_qd1", True),
    ("54", "mixed_line_1", False), ("54", "mixed_line_1", True),
    ("54", "mixed_line_7", True), ("51", "feedback_q1_qd1", True),
    ("51", "mixed_line_1", True), ("51", "mixed_line_7", True),
)


def canonical_report(report):
    """Normalize only relocated model/asset paths and the new optional trace receipt."""
    result = copy.deepcopy(report)
    result["checkpoint"] = "CHECKPOINT"
    key = "env.scene.robot.spawn.usd_path="
    if sum(s.startswith(key) for s in result["overrides"]) != 1:
        raise ValueError("Expected exactly one explicit asset path")
    result["overrides"] = [key + "PAYLOAD" if s.startswith(key) else s
                           for s in result["overrides"]]
    result.pop("motion_trace", None)
    return result


def assert_equal_report(reference, replay):
    before, after = canonical_report(reference), canonical_report(replay)
    changed = sorted(before.keys() ^ after.keys()) + sorted(
        key for key in before.keys() & after.keys() if before[key] != after[key]
    )
    if changed:
        raise ValueError("Historical report mismatch; stop without waiver: " + ",".join(changed))


def verify_gates(case, report):
    from doublefeet_rl.arena import SPEC
    from doublefeet_rl.evaluation import line_failures, stage_failures

    for row in report["per_environment"]:
        i = row["index"]
        common = dict(survived=not report["first_episode_failures"][i],
                      seconds=report["first_episode_seconds"][i])
        if row["stage_failures"] == ["no_samples"]:
            assert report["first_episode_failures"][i]
            assert report["first_episode_seconds"][i] <= 1.01
            continue
        assert row["stage_failures"] == stage_failures(row, **common)
        if "LineFollow" in case["task"]:
            assert row["line_failures"] == line_failures(
                row, **common, progress_m=report["forward_progress_m"][i],
                lap_length=SPEC.centerline_length,
            )
    return passed_starts(case, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    references, reference_reports, models, cases = {}, {}, {}, {}
    for name, expected in REFERENCES.items():
        directory = root / "outputs" / name
        path = directory / "manifest.json"
        assert sha(path) == expected
        manifest = json.loads(path.read_text())
        assert manifest["status"] == "awaiting_analysis"
        version = name[4:6]
        assert sha(manifest["candidate"]) == manifest["candidate_sha256"] == MODELS[version]
        models[version] = Path(manifest["candidate"])
        references[name] = manifest
        for case in manifest["cases"]:
            if case["name"] not in {job[1] for job in JOBS}:
                continue
            record = next(row for row in manifest["results"] if row["name"] == case["name"])
            rp = directory / (case["name"] + ".json")
            assert sha(rp) == record["report_sha256"]
            data = json.loads(rp.read_text())
            validate_report(case, data, manifest["candidate"])
            assert verify_gates(case, data) == record["passed"]
            cases[version, case["name"]] = case
            reference_reports[version, case["name"]] = (rp, data)
    original = references["diag54_feedback_delays_20261027"]["source_hashes"]
    changed = [name for name, digest in original.items() if sha(root / name) != digest]
    assert changed == ["tools/evaluate_policy.py"]
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    for version, old in list(models.items()):
        models[version] = frozen / "outputs/robust_inputs" / ("motion_candidate" + version + ".pt")
        shutil.copy2(old, models[version])
        assert sha(models[version]) == MODELS[version]
    for name in REFERENCES:
        shutil.copy2(root / "outputs" / name / "manifest.json", output / (name + "_reference.json"))
    for (version, name), (path, _) in reference_reports.items():
        shutil.copy2(path, output / ("reference" + version + "_" + name + ".json"))
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
    manifest = dict(status="evaluating", candidate=str(models["54"]),
                    candidate_sha256=MODELS["54"], models={k: str(v) for k, v in models.items()},
                    model_hashes=MODELS, reference_manifest_hashes=REFERENCES,
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, changed_reference_source_files=changed,
                    original_reference_source_hashes=original, jobs=JOBS, results=[],
                    no_training=True, accepted=False, hardware_qualified=False,
                    recovery_enabled=False, independent_acceptance=False,
                    scope="Exposed-case diagnostic, original physics/gates/noise. All environments "
                          "retained. Historical and on/off reports must match exactly except "
                          "relocated paths and new trace receipt; not full-state/RNG replay proof.")

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        plain_reports = {}
        for version, name, trace in JOBS:
            job = "model" + version + "_" + name + ("_trace" if trace else "_plain")
            case = copy.deepcopy(cases[version, name])
            case["overrides"] = ["env.scene.robot.spawn.usd_path=" + str(usd)
                                 if s.startswith("env.scene.robot.spawn.usd_path=") else s
                                 for s in case["overrides"]]
            report_path = output / (job + ".json")
            command = evaluation_command(sys.executable, case, models[version], report_path)
            trace_path = report_path.with_suffix(".npz")
            if trace:
                command += ["--motion-trace", str(trace_path)]
            manifest.update(current_job=job, current_command=command)
            save()
            with report_path.with_suffix(".log").open("x") as stream:
                subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(report_path.read_text())
            validate_report(case, report, models[version])
            assert_equal_report(reference_reports[version, name][1], report)
            compared_on_off = trace and (version, name) in plain_reports
            if compared_on_off:
                assert_equal_report(plain_reports[version, name], report)
            if not trace:
                assert "motion_trace" not in report
                plain_reports[version, name] = report
            else:
                receipt = report["motion_trace"]
                assert receipt["path"] == str(trace_path)
                assert receipt["sha256"] == sha(trace_path)
                assert receipt["num_envs"] == case["num_envs"] and receipt["step_dt_s"] == 0.02
            manifest["results"].append(dict(name=job, passed=verify_gates(case, report),
                                            attempts=case["num_envs"],
                                            report_sha256=sha(report_path),
                                            historical_report_equal=True,
                                            on_off_compared=compared_on_off,
                                            trace=report.get("motion_trace")))
            save()
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        assert all(sha(model) == MODELS[version] for version, model in models.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
