"""Six bounded descriptive traces after repeatability audit; original scores remain intact."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.diagnose_motion54 import MODELS, REFERENCES, canonical_report, verify_gates
from tools.diagnose_robustness import evaluation_command, validate_report
from tools.train_payload import sha
from tools.train_robustness import freeze_source

REPEAT_SHA = "7303312ae383db0131f83aa5dddebf0595382feb820e13528b1655adf5099ba9"
JOBS = tuple((version, name) for name in ("feedback_q1_qd1", "mixed_line_1", "mixed_line_7")
             for version in ("54", "51"))
PROOFS = ("protected_history_and_mask_unchanged", "cpu_torch_rng_unchanged",
          "policy_device_cuda_rng_unchanged", "same_run_historical_report_fields_unchanged")


def verify_receipt(receipt, path):
    if any(receipt.get(key) is not True for key in PROOFS):
        raise ValueError("Missing same-run export nonmutation proof")
    if (receipt["path"] != str(path) or receipt["sha256"] != sha(path)
            or receipt["bytes"] != path.stat().st_size or receipt["step_dt_s"] != 0.02):
        raise ValueError("Trace artifact identity mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    repeat_path = root / "outputs/repeatability54_motion_control_20261027/manifest.json"
    assert sha(repeat_path) == REPEAT_SHA
    repeat = json.loads(repeat_path.read_text())
    assert repeat["status"] == "awaiting_analysis"
    assert [r["passed"] for r in repeat["results"]] == [15, 15, 15, 16]
    assert all(all(r["pairing_vs_old1"].values()) for r in repeat["results"])
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    parents, sources, cases, historical, reference_paths = {}, {}, {}, {}, {}
    for name, digest in REFERENCES.items():
        run = root / "outputs" / name
        path = run / "manifest.json"
        assert sha(path) == digest
        m = json.loads(path.read_text())
        assert m["status"] == "awaiting_analysis"
        version = name[4:6]
        assert sha(m["candidate"]) == m["candidate_sha256"] == MODELS[version]
        parents[version] = m
        sources[name] = m
        for case in m["cases"]:
            if (version, case["name"]) not in JOBS:
                continue
            rp = run / (case["name"] + ".json")
            row = next(r for r in m["results"] if r["name"] == case["name"])
            assert sha(rp) == row["report_sha256"]
            report = json.loads(rp.read_text())
            assert verify_gates(case, report) == row["passed"]
            cases[version, case["name"]] = case
            historical[version, case["name"]] = report
            reference_paths[version, case["name"]] = rp
    original = sources["diag54_feedback_delays_20261027"]["source_hashes"]
    assert [name for name, digest in original.items() if sha(root / name) != digest] == [
        "tools/evaluate_policy.py"]
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    models = {}
    for version, parent in parents.items():
        models[version] = frozen / "outputs/robust_inputs" / ("trace54_model" + version + ".pt")
        shutil.copy2(parent["candidate"], models[version])
        assert sha(models[version]) == MODELS[version]
    for name in REFERENCES:
        shutil.copy2(root / "outputs" / name / "manifest.json", output / (name + "_reference.json"))
    shutil.copy2(repeat_path, output / "repeatability_manifest.json")
    for (version, name), path in reference_paths.items():
        shutil.copy2(path, output / ("reference" + version + "_" + name + ".json"))
    manifest = dict(status="evaluating", candidate=str(models["54"]),
                    candidate_sha256=MODELS["54"], model_hashes=MODELS,
                    models={k: str(v) for k, v in models.items()},
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, repeatability_manifest_sha256=REPEAT_SHA,
                    reference_manifest_hashes=REFERENCES, jobs=JOBS, results=[],
                    design="same_run_nonmutation_after_repeatability54",
                    scope="Descriptive exposed-case traces, no historical replay equality claim. "
                          "All historical/fresh scores and failures retained. Export integrity "
                          "proven within the same completed evaluation; initial pair evidence "
                          "does not guarantee identical future solver trajectories.",
                    no_training=True, accepted=False, hardware_qualified=False,
                    recovery_enabled=False, independent_acceptance=False)

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        controls = {}
        for version, name in JOBS:
            job = "model" + version + "_" + name + "_trace"
            case = copy.deepcopy(cases[version, name])
            usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
            assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
            case["overrides"] = ["env.scene.robot.spawn.usd_path=" + str(usd)
                                 if s.startswith("env.scene.robot.spawn.usd_path=") else s
                                 for s in case["overrides"]]
            rp = output / (job + ".json")
            trace = rp.with_suffix(".npz")
            command = evaluation_command(sys.executable, case, models[version], rp)
            command += ["--initial-state-audit", "--motion-trace", str(trace)]
            manifest.update(current_job=job, current_command=command)
            save()
            with rp.with_suffix(".log").open("x") as log:
                subprocess.run(command, cwd=frozen, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(rp.read_text())
            validate_report(case, report, models[version])
            old = historical[version, name]
            assert report["initial_domain"] == old["initial_domain"]
            verify_receipt(report["motion_trace"], trace)
            assert report["motion_trace"]["num_envs"] == case["num_envs"]
            if name not in controls:
                controls[name] = report
            pairing = compare_initial(controls[name], report, {})
            assert all(pairing.values())
            left, right = canonical_report(old), canonical_report(report)
            right.pop("initial_state_audit")
            differences = sorted(left.keys() ^ right.keys()) + sorted(
                k for k in left.keys() & right.keys() if left[k] != right[k])
            manifest["results"].append(dict(
                name=job, passed=verify_gates(case, report), attempts=case["num_envs"],
                historical_passed=verify_gates(case, old), report_sha256=sha(rp),
                historical_fields_differing=differences, initial_pairing=pairing,
                trace=report["motion_trace"], accepted=False,
            ))
            save()
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        assert all(sha(path) == MODELS[version] for version, path in models.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
