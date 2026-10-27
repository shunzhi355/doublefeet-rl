"""Eight fixed complete auxiliary traces, observational only; never replace scores.

Both59/61, all four exposed seeds,512 environments and30 seconds each. Historical
reports remain authoritative. Export only existing evaluator buffers after scoring.
No training, independent seed claim, physical change, added observation or new gate.
"""

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.compare_auxiliary52 import validate_auxiliary
from tools.compare_auxiliary61 import normalized
from tools.diagnose_motion54 import canonical_report
from tools.finish_robust_evaluation52 import evaluation_command
from tools.trace_motion57 import verify_receipt
from tools.train_payload import sha
from tools.train_robustness import freeze_source

REFERENCE = "aux61_three_seed_controls_20261027"
MANIFEST = "d93a6f9a3e315acbaac9c1cb985a2ea419491be7df73c6c38730f5fe94d247df"
COMPARISON = "68f62096aa61841427db3427e20dc8fdc1c0ee0593ca94eebb963aaa469bf637"
MODELS = {
    "59": "ea73a4a22b79ebd7803383d5885cd85d8f00aca3f10f6162f2625efe7fb8dd1b",
    "61": "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872",
}
SEEDS = (217, 216, 215, 214)
JOBS = tuple((str(v), seed) for seed in SEEDS for v in (61, 59))
DESIGN = "all4096_auxiliary59_61_post_evaluation_buffers"


def trace_case(original, usd):
    """Require the complete original cohort; only relocate the payload asset."""
    if (original.get("num_envs"), original.get("seconds"), original.get("task")) != (
        512, 30, "DoubleFeet-SupportYawMemoryWalk-v7"
    ) or original.get("seed") not in SEEDS:
        raise ValueError("Require complete original512-env30s v7 auxiliary cohort")
    normalized(original)  # Reject missing/duplicated payload paths.
    result = copy.deepcopy(original)
    prefix = "env.scene.robot.spawn.usd_path="
    result["overrides"] = [prefix + str(usd) if x.startswith(prefix) else x
                           for x in original["overrides"]]
    return result


def historical_fields_differing(old, fresh):
    left, right = canonical_report(old), canonical_report(fresh)
    right.pop("initial_state_audit", None)
    return sorted(left.keys() ^ right.keys()) + sorted(
        k for k in left.keys() & right.keys() if left[k] != right[k]
    )


def references(root, *, require_current_source=True):
    """Verify all2048 paired original59/61 records, not only failing environments."""
    run = root / "outputs" / REFERENCE
    mp, cp = run / "manifest.json", run / "comparison.json"
    assert sha(mp) == MANIFEST and sha(cp) == COMPARISON
    m, comparisons = json.loads(mp.read_text()), json.loads(cp.read_text())
    assert m["status"] == "awaiting_analysis" and m["comparison_sha256"] == COMPARISON
    assert m["candidate_sha256"] == MODELS["61"]
    assert [c["seed"] for c in comparisons] == list(SEEDS)
    assert all(sha(run / n) == h for n, h in m["reference_file_sha256"].items())
    assert all(sha(run / "frozen" / n) == h for n, h in m["source_hashes"].items())
    # The diagnostic launcher still requires unchanged current code. Historical
    # read-only tests may audit the original frozen source after later additions.
    if require_current_source:
        assert all(sha(root / n) == h for n, h in m["source_hashes"].items())
    models, reports, cases = {}, {}, {}
    paths = {"reference_aux61_manifest.json": mp, "reference_comparison.json": cp}
    for version in MODELS:
        p = run / f"reference{version}_manifest.json"
        parent = json.loads(p.read_text())
        models[version] = Path(parent["candidate"])
        assert sha(models[version]) == parent["candidate_sha256"] == MODELS[version]
        paths[p.name] = p
    for comparison in comparisons:
        seed = comparison["seed"]
        original = (m["reused217_case"] if seed == 217 else
                    next(j["case"] for j in m["cases"] if j["seed"] == seed))
        trace_case(original, Path("PAYLOAD"))
        cases[seed] = original
        assert [p["env"] for p in comparison["pairs"]] == list(range(512))
        for version in MODELS:
            name = (f"candidate61_seed{seed}.json" if version == "61" and seed != 217
                    else f"reference{version}_seed{seed}.json")
            p = run / name
            expected = (m["reference_file_sha256"][name] if name.startswith("reference") else
                        next(r["report_sha256"] for r in m["results"]
                             if r["name"] == p.stem))
            assert sha(p) == expected
            report = json.loads(p.read_text())
            # Reference59 relocated its payload earlier; preserve every other setting.
            own_case = copy.deepcopy(original)
            own_case["overrides"] = report["overrides"]
            assert normalized(own_case) == normalized(original)
            passed = validate_auxiliary(own_case, report, report["checkpoint"])
            assert passed == comparison["passed"][version]
            assert report["per_environment"] == [r["policy" + version]
                                                  for r in comparison["pairs"]]
            reports[version, seed] = report
            paths[f"historical{version}_seed{seed}.json"] = p
        assert reports["59", seed]["initial_domain"] == reports["61", seed]["initial_domain"]
    return m, models, reports, cases, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    root = Path(__file__).resolve().parents[1]
    claim = root / "outputs/robust_holdout_3600_claim.json"
    assert not claim.exists()
    reference, original_models, historical, originals, paths = references(root)
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    models = {}
    for v, p in original_models.items():
        models[v] = frozen / "outputs/robust_inputs" / f"motion_aux61_model{v}.pt"
        shutil.copy2(p, models[v])
        assert sha(models[v]) == MODELS[v]
    for name, path in paths.items():
        shutil.copy2(path, output / name)
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
    cases = {s: trace_case(originals[s], usd) for s in SEEDS}
    manifest = dict(
        status="evaluating", design=DESIGN, jobs=JOBS, cases=cases, results=[],
        model_hashes=MODELS, models={v: str(p) for v, p in models.items()},
        candidate=str(models["61"]), candidate_sha256=MODELS["61"],
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                              text=True).strip(),
        source_hashes=hashes, unchanged_reference_source_hashes=reference["source_hashes"],
        reference_manifest_sha256=MANIFEST, reference_comparison_sha256=COMPARISON,
        reference_file_sha256={n: sha(p) for n, p in paths.items()},
        scope=__doc__, observations_corruption=False,
        observation_noise_scope="Original auxiliary: corruption OFF, despite stored2x bounds. "
                                "Not noisy-sensor qualification; noisy formal cases are separate.",
        historical_scores_replaced=False, no_training=True, accepted=False,
        hardware_qualified=False, recovery_enabled=False, independent_acceptance=False,
        exact_future_solver_rng_pairing_claimed=False,
    )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        controls = {}
        for version, seed in JOBS:
            name = f"model{version}_seed{seed}_trace"
            rp = output / (name + ".json")
            trace = rp.with_suffix(".npz")
            case = cases[seed]
            command = evaluation_command(sys.executable, case, models[version], rp, noise=False)
            command += ["--initial-state-audit", "--motion-trace", str(trace)]
            manifest.update(current_job=name, current_command=command)
            save()
            with rp.with_suffix(".log").open("x") as log:
                subprocess.run(command, cwd=frozen, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(rp.read_text())
            passed = validate_auxiliary(case, report, models[version])
            old = historical[version, seed]
            assert report["initial_domain"] == old["initial_domain"]
            verify_receipt(report["motion_trace"], trace)
            assert report["motion_trace"]["num_envs"] == 512
            controls.setdefault(seed, report)
            pairing = compare_initial(controls[seed], report, {})
            assert all(pairing.values())
            manifest["results"].append(dict(
                name=name, policy=version, seed=seed, passed=passed, attempts=512,
                survivors=report["survivors"],
                historical_passed=sum(not e["stage_failures"] for e in old["per_environment"]),
                historical_fields_differing=historical_fields_differing(old, report),
                report_sha256=sha(rp), trace=report["motion_trace"],
                initial_pairing=pairing, accepted=False,
            ))
            save()
        assert all(sha(frozen / n) == sha(root / n) == h for n, h in hashes.items())
        assert all(sha(p) == MODELS[v] for v, p in models.items())
        assert all(sha(p) == manifest["reference_file_sha256"][n] for n, p in paths.items())
        assert not claim.exists()
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
