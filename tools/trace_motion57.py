"""Four fixed56/57 line traces; descriptive only, never replace historical scores."""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.diagnose_motion54 import canonical_report, verify_gates
from tools.diagnose_robustness import evaluation_command, validate_report
from tools.train_payload import sha
from tools.train_robustness import freeze_source

MODELS = {
    "56": "5f222eeb172c3433eea55994f7854c2b341fa28a8338f3265faeffd5c57890f4",
    "57": "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4",
}
REFERENCES = {
    "diag56_exposed_mixed_lines_20261027":
        "c43f21742579b4e8ad9b02e91855506799379fb73f05357b2fd2367667f7acd8",
    "diag57_exposed_mixed_lines_20261027":
        "e586b086c1dcb5bbec7bcbb27a12068e9bb029dbfd4c7051add076f05185a384",
}
JOBS = tuple((version, name) for name in ("mixed_line_4", "mixed_line_7")
             for version in ("57", "56"))
DESIGN = "post_eval_buffers_motion57"
PROOFS = ("protected_history_and_mask_unchanged", "cpu_torch_rng_unchanged",
          "policy_device_cuda_rng_unchanged", "same_run_historical_report_fields_unchanged")


def verify_receipt(receipt, path):
    if any(receipt.get(key) is not True for key in PROOFS):
        raise ValueError("Missing same-run export nonmutation proof")
    if (receipt["path"] != str(path) or receipt["sha256"] != sha(path)
            or receipt["bytes"] != path.stat().st_size or receipt["step_dt_s"] != 0.02):
        raise ValueError("Trace artifact identity mismatch")


def trace_case(original, usd):
    """Keep the entire original150s8-env case; relocate only the verified asset."""
    seeds = {"mixed_line_4": 3575, "mixed_line_7": 3578}
    if (original.get("name") not in seeds
            or original.get("seed") != seeds[original["name"]]
            or original.get("num_envs") != 8 or original.get("seconds") != 150
            or original.get("task") != "DoubleFeet-MemoryRobustLineFollow-v5"):
        raise ValueError("Only the two complete original8-env150s line cases are in scope")
    key = "env.scene.robot.spawn.usd_path="
    if sum(s.startswith(key) for s in original["overrides"]) != 1:
        raise ValueError("Exactly one explicit payload asset required")
    case = copy.deepcopy(original)
    case["overrides"] = [key + str(usd) if s.startswith(key) else s
                         for s in case["overrides"]]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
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
            validate_report(case, report, m["candidate"])
            assert verify_gates(case, report) == row["passed"]
            assert case["num_envs"] == 8 and case["seconds"] == 150
            cases[version, case["name"]] = case
            historical[version, case["name"]] = report
            reference_paths[version, case["name"]] = rp
    original = sources["diag57_exposed_mixed_lines_20261027"]["source_hashes"]
    assert len(original) == 339
    assert all(sha(root / name) == digest for name, digest in original.items())
    assert all(sha(root / "outputs/diag57_exposed_mixed_lines_20261027/frozen" / name) == digest
               for name, digest in original.items())
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    models = {}
    for version, parent in parents.items():
        models[version] = frozen / "outputs/robust_inputs" / ("motion57_model" + version + ".pt")
        shutil.copy2(parent["candidate"], models[version])
        assert sha(models[version]) == MODELS[version]
    for name in REFERENCES:
        shutil.copy2(root / "outputs" / name / "manifest.json", output / (name + "_reference.json"))
    for (version, name), path in reference_paths.items():
        shutil.copy2(path, output / ("reference" + version + "_" + name + ".json"))
    manifest = dict(status="evaluating", candidate=str(models["57"]),
                    candidate_sha256=MODELS["57"], model_hashes=MODELS,
                    models={k: str(v) for k, v in models.items()},
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    source_hashes=hashes, unchanged_reference57_source_hashes=original,
                    reference_manifest_hashes=REFERENCES, jobs=JOBS, results=[],
                    design=DESIGN,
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
            usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
            assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
            case = trace_case(cases[version, name], usd)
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
        assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
