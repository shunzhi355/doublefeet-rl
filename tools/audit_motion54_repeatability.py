"""Fixed old1/new1/old2/new2 controls after the54 motion suite stopped; no training."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.diagnose_motion54 import MODELS, canonical_report, verify_gates
from tools.diagnose_robustness import evaluation_command, validate_report
from tools.train_payload import sha
from tools.train_robustness import freeze_source

SOURCES = (
    ("old", "diag54_feedback_delays_20261027",
     "35c99362f47a15241d96b1c3f1e98d3e9e900b14e5138d5ff901aec48852a0b0"),
    ("new", "motion54_parent51_control_20261027",
     "1ba0fe74cb9d60ac80e79bfd12da1fbf4f5fd9372742e660158bf561b5f9347c"),
)
ORDER = (("old", 1), ("new", 1), ("old", 2), ("new", 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    parents = {}
    for label, name, digest in SOURCES:
        run = root / "outputs" / name
        assert sha(run / "manifest.json") == digest
        m = json.loads((run / "manifest.json").read_text())
        assert m["status"] == ("awaiting_analysis" if label == "old" else "error")
        assert sha(m["candidate"]) == m["candidate_sha256"] == MODELS["54"]
        assert all(sha(run / "frozen" / p) == h for p, h in m["source_hashes"].items())
        parents[label] = (run, m)
    old_run, old = parents["old"]
    case = next(c for c in old["cases"] if c["name"] == "feedback_q1_qd1")
    assert (case["seed"], case["seconds"], case["num_envs"]) == (3371, 30, 16)
    rp = old_run / "feedback_q1_qd1.json"
    assert sha(rp) == "3fc5b33a7eebf6728e2a74470a53a48d5424a1c81be7b3e59b97521fa252a3a8"
    reference = json.loads(rp.read_text())
    assert verify_gates(case, reference) == 15
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, _ = freeze_source(root, output)
    model = frozen / "outputs/robust_inputs/repeat54_candidate.pt"
    shutil.copy2(old["candidate"], model)
    assert sha(model) == MODELS["54"]
    shutil.copy2(rp, output / "reference54_feedback.json")
    for label, (directory, _) in parents.items():
        shutil.copy2(directory / "manifest.json", output / (label + "_source_manifest.json"))
    manifest = dict(status="evaluating", candidate=str(model), candidate_sha256=MODELS["54"],
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, case=case, sources=SOURCES, order=ORDER, results=[],
                    environment_switches={k: os.environ.get(k) for k in (
                        "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG",
                        "OMP_NUM_THREADS")},
                    no_training=True, trace_enabled=False, accepted=False,
                    hardware_qualified=False, independent_acceptance=False,
                    scope="Four fixed16env30s controls. Original gates stay exact. All pass/fail "
                          "counts preserved, not averaged into acceptance or best-repeat chosen. "
                          "Initial snapshots compare full recorded state/actor and CPU+CUDA RNG; "
                          "no claim of measured future RNG or exact solver trajectory.")

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        first = None
        for label, repetition in ORDER:
            name = label + "_" + str(repetition)
            source, source_manifest = parents[label]
            source = source / "frozen"
            report_path = output / (name + ".json")
            command = evaluation_command(sys.executable, case, model, report_path)
            command.append("--initial-state-audit")
            environment = dict(
                os.environ, PYTHONPATH=str(source / "src") + os.pathsep + str(source))
            manifest.update(current_job=name, current_command=command)
            save()
            with report_path.with_suffix(".log").open("x") as log:
                subprocess.run(command, cwd=source, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(report_path.read_text())
            validate_report(case, report, model)
            assert report["initial_domain"] == reference["initial_domain"]
            assert report["initial_state_audit"]["snapshot_read_only_verified"] is True
            assert "motion_trace" not in report
            if first is None:
                first = report
            historical = canonical_report(reference)
            replay = canonical_report(report)
            replay.pop("initial_state_audit")
            differences = sorted(historical.keys() ^ replay.keys()) + sorted(
                k for k in historical.keys() & replay.keys() if historical[k] != replay[k])
            manifest["results"].append(dict(
                name=name, report_sha256=sha(report_path),
                source_commit=source_manifest["source_commit"],
                passed=verify_gates(case, report), attempts=16, survivors=report["survivors"],
                pairing_vs_old1=compare_initial(first, report, {}),
                historical_fields_differing=differences,
                yaw_rmse_per_environment=[r["yaw_rate_rmse_rad_s"]
                                          for r in report["per_environment"]],
                failures_per_environment=[r["stage_failures"] for r in report["per_environment"]],
            ))
            save()
        for directory, parent in parents.values():
            assert all(sha(directory / "frozen" / p) == h
                       for p, h in parent["source_hashes"].items())
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
