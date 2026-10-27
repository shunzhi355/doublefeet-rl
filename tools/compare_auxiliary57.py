"""Three complete512-env controls for57, retaining both exposed214/215 regressions.

Parent56 on new216, then57 on original215 and214. Evaluation only, no subsets,
no full-state/RNG or independent qualification claim. Every339 training source
file must remain unchanged; only the new control tool/tests/documents are added.
"""

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tools.compare_auxiliary52 import validate_auxiliary
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

SOURCE57 = "23b8ccedf42df91cef746a238cc5518f41fc57f0"
MANIFEST56 = "d4fb25f4db06d30f59e1b792ec38b6c62ab44344a9cfda213b226ac530516452"
MODEL56 = "5f222eeb172c3433eea55994f7854c2b341fa28a8338f3265faeffd5c57890f4"
AUX56 = "dcc74f74007ad2ac3a5c1f5afbc85a5f060778dc609058c3d8e2dd1fce43b5b2"
REPORT215 = "fbb7b49f2b1bf6707d1cd2eb75efca9b955c54a686bee14b1a01924b4dbd2305"
REPORT214 = "9fb09ba5dcc6ef410b73e9c23248d11f0ca1071894b85988c27ad586753c4f9c"
SCOPES = (("support_yaw_small_step", 214), ("support_clearance_small_step", 215),
          ("support_clearance_continue", 216))


def control_case(original, usd, profile, seed):
    if (profile, seed) not in SCOPES:
        raise ValueError("Only the three complete preregistered auxiliary controls are supported")
    if (original["task"], original["num_envs"], original["seconds"], original["seed"]) != (
            "DoubleFeet-SupportYawMemoryWalk-v7", 512, 30, seed):
        raise ValueError("Require exact512-env30s auxiliary configuration, never failed subsets")
    result = copy.deepcopy(original)
    asset_key = "env.scene.robot.spawn.usd_path="
    if sum(s.startswith(asset_key) for s in original["overrides"]) != 1:
        raise ValueError("Require exactly one explicit payload asset")
    result["overrides"] = [asset_key + str(usd) if s.startswith(asset_key) else s
                           for s in original["overrides"]]
    _, setup = training_setup(profile, usd)
    expected = [s for s in [*setup, *policy_noise_overrides(2)] if s.startswith("env.")]
    if result["overrides"] != expected:
        raise ValueError("Every original environment setting must be preserved")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--reference57-manifest-sha256", required=True)
    parser.add_argument("--reference57-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(not re.fullmatch(r"[a-f0-9]{64}", v)
            for v in (args.checkpoint_sha256, args.reference57_manifest_sha256,
                      args.reference57_report_sha256)):
        parser.error("Fresh safe run name and explicitly reviewed SHA256 values required")
    root = Path(__file__).resolve().parents[1]
    runs = {56: root/"outputs/robust56_support_clearance_small_step_20261027",
            57: root/"outputs/robust57_support_clearance_continue_20261027"}
    aux56 = root/"outputs/aux56_dual_controls_20261027"
    manifest_paths = {str(k): p/"manifest.json" for k, p in runs.items()}
    manifest_paths["aux56"] = aux56/"manifest.json"
    assert sha(manifest_paths["56"]) == MANIFEST56
    assert sha(manifest_paths["aux56"]) == AUX56
    assert sha(manifest_paths["57"]) == args.reference57_manifest_sha256
    models = {k: json.loads(manifest_paths[str(k)].read_text()) for k in runs}
    auxiliary = json.loads(manifest_paths["aux56"].read_text())
    assert all(m["status"] == "awaiting_analysis" for m in (*models.values(), auxiliary))
    assert models[57]["source_commit"] == SOURCE57
    assert models[57]["arguments"]["profile"] == "support_clearance_continue"
    assert models[57]["arguments"]["iterations"] == 600
    assert models[57]["training_seed"] == 116 and models[57]["training_num_envs"] == 512
    assert models[57]["parent_manifest_sha256"] == MANIFEST56
    assert sha(models[56]["candidate"]) == models[56]["candidate_sha256"] == MODEL56
    assert sha(models[57]["candidate"]) == models[57]["candidate_sha256"] == args.checkpoint_sha256
    report_paths = {214: aux56/"candidate56_seed214.json"}
    for k, seed in ((56, 215), (57, 216)):
        report_paths[seed] = runs[k]/"frozen/outputs/iterations"/runs[k].name/"evaluation.json"
    expected_reports = {214: REPORT214, 215: REPORT215, 216: args.reference57_report_sha256}
    assert all(sha(p) == expected_reports[seed] for seed, p in report_paths.items())
    reports = {seed: json.loads(p.read_text()) for seed, p in report_paths.items()}
    old_job = next(j for j in auxiliary["cases"] if j["name"] == "candidate56_seed214")
    assert old_job["policy"] == 56 and old_job["reference"] == 55
    old_row = next(r for r in auxiliary["results"] if r["name"] == "candidate56_seed214")
    assert old_row["report_sha256"] == REPORT214 and old_row["passed"] == 508
    originals = {214: old_job["case"]}
    for k, seed in ((56, 215), (57, 216)):
        originals[seed] = dict(name="auxiliary_training_domain", task=models[k]["training_task"],
            num_envs=512, seconds=30, seed=seed,
            overrides=[s for s in models[k]["training_overrides"] if s.startswith("env.")])
    counts = {}
    reference_checkpoints = {214: auxiliary["candidate"], 215: models[56]["candidate"],
                             216: models[57]["candidate"]}
    for seed in (214, 215, 216):
        checkpoint = reference_checkpoints[seed]
        assert sha(checkpoint) == (args.checkpoint_sha256 if seed == 216 else MODEL56)
        counts[seed] = validate_auxiliary(originals[seed], reports[seed], checkpoint)
    assert counts[214] == 508 and counts[215] == 509
    unchanged = models[57]["source_hashes"]
    assert len(unchanged) == 339
    assert all(sha(Path(models[57]["frozen_root"])/p) == h for p, h in unchanged.items())
    assert all(sha(root/p) == h for p, h in unchanged.items())
    output = root/"outputs"/args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assert all(sha(frozen/p) == h for p, h in unchanged.items())
    copied = {}
    for k in (56, 57):
        copied[k] = frozen/f"outputs/robust_inputs/auxiliary_candidate{k}.pt"
        shutil.copy2(models[k]["candidate"], copied[k])
        assert sha(copied[k]) == models[k]["candidate_sha256"]
    for key, p in manifest_paths.items():
        shutil.copy2(p, output/f"reference{key}_manifest.json")
    for seed, p in report_paths.items():
        shutil.copy2(p, output/f"reference_seed{seed}.json")
    usd = frozen/"outputs/robust_inputs/base_plus1kg.usd"
    assert all(sha(usd) == sha(p/"frozen/outputs/robust_inputs/base_plus1kg.usd")
               for p in (*runs.values(), aux56))
    jobs = [dict(name="parent56_seed216", policy=56, seed=216,
                 case=control_case(originals[216], usd, "support_clearance_continue", 216)),
            dict(name="candidate57_seed215", policy=57, seed=215,
                 case=control_case(originals[215], usd, "support_clearance_small_step", 215)),
            dict(name="candidate57_seed214", policy=57, seed=214,
                 case=control_case(originals[214], usd, "support_yaw_small_step", 214))]
    manifest = dict(status="evaluating", candidate=str(copied[57]),
        candidate_sha256=args.checkpoint_sha256, parent56_sha256=MODEL56,
        reference_manifest_sha256={k: sha(p) for k, p in manifest_paths.items()},
        reference_report_sha256={str(seed): sha(p) for seed, p in report_paths.items()},
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                              text=True).strip(),
        source_hashes=hashes, unchanged_reference57_source_hashes=unchanged,
        cases=jobs, results=[], no_training=True, accepted=False, hardware_qualified=False,
        recovery_enabled=False, scope=__doc__)

    def save():
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    comparisons = []
    try:
        for job in jobs:
            name, policy, seed = job["name"], job["policy"], job["seed"]
            path = output/(name+".json")
            command = evaluation_command(sys.executable, job["case"], copied[policy], path,
                                         noise=False)
            manifest.update(current_job=name, current_command=command)
            save()
            with path.with_suffix(".log").open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            observed = json.loads(path.read_text())
            count = validate_auxiliary(job["case"], observed, copied[policy])
            assert observed["initial_domain"] == reports[seed]["initial_domain"]
            a, b = (observed, reports[seed]) if policy == 56 else (reports[seed], observed)
            pairs = [dict(env=x["index"], parent56=x, candidate57=y) for x, y in
                     zip(a["per_environment"], b["per_environment"], strict=True)]
            comparisons.append(dict(name=name, seed=seed, attempts=512,
                parent56_passed=count if policy == 56 else counts[seed],
                candidate57_passed=counts[seed] if policy == 56 else count,
                parent56_survivors=a["survivors"], candidate57_survivors=b["survivors"],
                actual_domain_identical=True, exact_full_state_pairing_claimed=False,
                pairs=pairs, accepted=False))
            manifest["results"].append(dict(name=name, passed=count, attempts=512,
                                             report_sha256=sha(path)))
            save()
        comparison = output/"comparison.json"
        comparison.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        manifest["comparison_sha256"] = sha(comparison)
        assert all(sha(p) == manifest["reference_manifest_sha256"][k]
                   for k, p in manifest_paths.items())
        assert all(sha(p) == manifest["reference_report_sha256"][str(seed)]
                   for seed, p in report_paths.items())
        assert all(sha(frozen/p) == h for p, h in hashes.items())
        assert all(sha(copied[k]) == models[k]["candidate_sha256"] for k in copied)
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
