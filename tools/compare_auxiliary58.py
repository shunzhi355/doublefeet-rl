"""Four complete512-env exposed controls for58; evaluation only, no failed subsets.

Parent57 on new217;58 on unchanged original216/215/214 cases. Recorded domain
pairing is required, not full future state/RNG replay or causal attribution.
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

SOURCE58 = "c8ce10bd690980c804f1fc0d4ceb308d32f3451c"
MANIFEST57 = "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747"
MODEL57 = "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4"
AUX57 = "604f490574ac528609aa2262b250cd13d922172e0fc446edd21bd52c01848285"
REPORT216 = "422145de6ba96b88ba2c75a623518ce78ae621f7d75c40310b812f78205add67"
REPORT215 = "969ae207719e6edc02382e3e9fc56ddc82b7a3a6eee6236f142b3d365ef525af"
REPORT214 = "41109ad47da8ed88b1e83fe528478333f773787dd276219795646cc44944203b"
SCOPES = (("support_yaw_small_step", 214), ("support_clearance_small_step", 215),
          ("support_clearance_continue", 216), ("support_yaw15_small_step", 217))


def control_case(original, usd, profile, seed):
    if (profile, seed) not in SCOPES:
        raise ValueError("Only four complete preregistered auxiliary controls are supported")
    task = ("DoubleFeet-SupportYaw15MemoryWalk-v8" if seed == 217
            else "DoubleFeet-SupportYawMemoryWalk-v7")
    if (original["task"], original["num_envs"], original["seconds"], original["seed"]) != (
            task, 512, 30, seed):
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
    parser.add_argument("--reference58-manifest-sha256", required=True)
    parser.add_argument("--reference58-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(not re.fullmatch(r"[a-f0-9]{64}", v)
            for v in (args.checkpoint_sha256, args.reference58_manifest_sha256,
                      args.reference58_report_sha256)):
        parser.error("Fresh safe run name and explicitly reviewed SHA256 values required")
    root = Path(__file__).resolve().parents[1]
    runs = {57: root/"outputs/robust57_support_clearance_continue_20261027",
            58: root/"outputs/robust58r2_support_yaw15_small_step_20261027"}
    aux57 = root/"outputs/aux57_three_seed_controls_20261027"
    manifest_paths = {str(k): p/"manifest.json" for k, p in runs.items()}
    manifest_paths["aux57"] = aux57/"manifest.json"
    assert sha(manifest_paths["57"]) == MANIFEST57
    assert sha(manifest_paths["aux57"]) == AUX57
    assert sha(manifest_paths["58"]) == args.reference58_manifest_sha256
    models = {k: json.loads(manifest_paths[str(k)].read_text()) for k in runs}
    auxiliary = json.loads(manifest_paths["aux57"].read_text())
    assert all(m["status"] == "awaiting_analysis" for m in (*models.values(), auxiliary))
    assert models[58]["source_commit"] == SOURCE58
    assert models[58]["arguments"]["profile"] == "support_yaw15_small_step"
    assert models[58]["training_task"] == "DoubleFeet-SupportYaw15MemoryWalk-v8"
    assert models[58]["arguments"]["iterations"] == 600
    assert models[58]["training_seed"] == 117 and models[58]["training_num_envs"] == 512
    assert models[58]["parent_manifest_sha256"] == MANIFEST57
    assert sha(models[57]["candidate"]) == models[57]["candidate_sha256"] == MODEL57
    assert sha(models[58]["candidate"]) == models[58]["candidate_sha256"] == args.checkpoint_sha256
    report_paths = {s: aux57/f"candidate57_seed{s}.json" for s in (214, 215)}
    for k, seed in ((57, 216), (58, 217)):
        report_paths[seed] = runs[k]/"frozen/outputs/iterations"/runs[k].name/"evaluation.json"
    expected_reports = {214: REPORT214, 215: REPORT215, 216: REPORT216,
                        217: args.reference58_report_sha256}
    assert all(sha(p) == expected_reports[s] for s, p in report_paths.items())
    reports = {s: json.loads(p.read_text()) for s, p in report_paths.items()}
    originals = {}
    for seed in (214, 215):
        old_job = next(j for j in auxiliary["cases"] if j["name"] == f"candidate57_seed{seed}")
        assert old_job["policy"] == 57 and old_job["seed"] == seed
        old_row = next(r for r in auxiliary["results"] if r["name"] == old_job["name"])
        assert old_row["report_sha256"] == expected_reports[seed]
        assert old_row["passed"] == {214: 510, 215: 509}[seed]
        originals[seed] = old_job["case"]
    for k, seed in ((57, 216), (58, 217)):
        originals[seed] = dict(name="auxiliary_training_domain", task=models[k]["training_task"],
            num_envs=512, seconds=30, seed=seed,
            overrides=[s for s in models[k]["training_overrides"] if s.startswith("env.")])
    reference_checkpoints = {214: auxiliary["candidate"], 215: auxiliary["candidate"],
                             216: models[57]["candidate"], 217: models[58]["candidate"]}
    counts = {}
    for seed in (214, 215, 216, 217):
        cp = reference_checkpoints[seed]
        assert sha(cp) == (args.checkpoint_sha256 if seed == 217 else MODEL57)
        counts[seed] = validate_auxiliary(originals[seed], reports[seed], cp)
    assert (counts[214], counts[215], counts[216]) == (510, 509, 512)
    unchanged = models[58]["source_hashes"]
    assert len(unchanged) == 358
    assert all(sha(Path(models[58]["frozen_root"])/p) == h for p, h in unchanged.items())
    assert all(sha(root/p) == h for p, h in unchanged.items())
    output = root/"outputs"/args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assert all(sha(frozen/p) == h for p, h in unchanged.items())
    copied = {}
    for k in (57, 58):
        copied[k] = frozen/f"outputs/robust_inputs/auxiliary_candidate{k}.pt"
        shutil.copy2(models[k]["candidate"], copied[k])
        assert sha(copied[k]) == models[k]["candidate_sha256"]
    for key, p in manifest_paths.items():
        shutil.copy2(p, output/f"reference{key}_manifest.json")
    for seed, p in report_paths.items():
        shutil.copy2(p, output/f"reference_seed{seed}.json")
    usd = frozen/"outputs/robust_inputs/base_plus1kg.usd"
    assert all(sha(usd) == sha(p/"frozen/outputs/robust_inputs/base_plus1kg.usd")
               for p in (*runs.values(), aux57))
    profiles = dict((seed, profile) for profile, seed in SCOPES)
    jobs = [dict(name="parent57_seed217", policy=57, seed=217,
                 case=control_case(originals[217], usd, profiles[217], 217))]
    jobs += [dict(name=f"candidate58_seed{seed}", policy=58, seed=seed,
                  case=control_case(originals[seed], usd, profiles[seed], seed))
             for seed in (216, 215, 214)]
    manifest = dict(status="evaluating", candidate=str(copied[58]),
        candidate_sha256=args.checkpoint_sha256, parent57_sha256=MODEL57,
        reference_manifest_sha256={k: sha(p) for k, p in manifest_paths.items()},
        reference_report_sha256={str(s): sha(p) for s, p in report_paths.items()},
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                              text=True).strip(),
        source_hashes=hashes, unchanged_reference58_source_hashes=unchanged,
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
            a, b = (observed, reports[seed]) if policy == 57 else (reports[seed], observed)
            pairs = [dict(env=x["index"], parent57=x, candidate58=y) for x, y in
                     zip(a["per_environment"], b["per_environment"], strict=True)]
            comparisons.append(dict(name=name, seed=seed, attempts=512,
                parent57_passed=count if policy == 57 else counts[seed],
                candidate58_passed=counts[seed] if policy == 57 else count,
                parent57_survivors=a["survivors"], candidate58_survivors=b["survivors"],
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
        assert all(sha(p) == manifest["reference_report_sha256"][str(s)]
                   for s, p in report_paths.items())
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
