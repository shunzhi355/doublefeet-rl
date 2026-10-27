"""Two complete512-env exposed controls for56; never train or select subsets.

Run parent55 on56's seed215 configuration, then56 on the unchanged original55
seed214 configuration. Match every recorded physical-domain field; no claim of
exact full-state/RNG replay or independent acceptance.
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

RUN56 = "robust56_support_clearance_small_step_20261027"
RUN55 = "robust55_support_yaw_small_step_20261027"
SOURCE56 = "daba9c0d757c580f26b58faf5fbd5855574aa352"
MANIFEST55 = "ec7173b8a1108c1ef35de7f31a42117f61f1622cb96967de5dfec5d8f25c95db"
REPORT55 = "871d65281f6f587b11fba22b4918eb592d56d3b849150f5706aa5b4a188a3771"
MODEL55 = "a4ed8aa044e0a2e0c1e19b291031c9bb19c7b72fac6691724544e3cee313c62e"


def control_case(original, usd, profile, seed):
    if (profile, seed) not in (("support_yaw_small_step", 214),
                               ("support_clearance_small_step", 215)):
        raise ValueError("Only the two complete preregistered auxiliary controls are supported")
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
    parser.add_argument("--reference56-manifest-sha256", required=True)
    parser.add_argument("--reference56-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(not re.fullmatch(r"[a-f0-9]{64}", v)
            for v in (args.checkpoint_sha256, args.reference56_manifest_sha256,
                      args.reference56_report_sha256)):
        parser.error("Fresh safe run name and explicitly reviewed SHA256 values required")
    root = Path(__file__).resolve().parents[1]
    runs = {55: root / "outputs" / RUN55, 56: root / "outputs" / RUN56}
    manifests = {k: p / "manifest.json" for k, p in runs.items()}
    report_paths = {k: p / "frozen/outputs/iterations" / p.name / "evaluation.json"
                    for k, p in runs.items()}
    assert sha(manifests[55]) == MANIFEST55 and sha(report_paths[55]) == REPORT55
    assert sha(manifests[56]) == args.reference56_manifest_sha256
    assert sha(report_paths[56]) == args.reference56_report_sha256
    models = {k: json.loads(p.read_text()) for k, p in manifests.items()}
    reports = {k: json.loads(p.read_text()) for k, p in report_paths.items()}
    assert all(m["status"] == "awaiting_analysis" for m in models.values())
    assert models[56]["source_commit"] == SOURCE56
    assert models[56]["arguments"]["profile"] == "support_clearance_small_step"
    assert models[56]["arguments"]["iterations"] == 600
    assert models[56]["training_seed"] == 115 and models[56]["training_num_envs"] == 512
    assert models[56]["parent_manifest_sha256"] == MANIFEST55
    assert sha(models[55]["candidate"]) == models[55]["candidate_sha256"] == MODEL55
    assert sha(models[56]["candidate"]) == models[56]["candidate_sha256"] == args.checkpoint_sha256
    originals = {k: dict(name="auxiliary_training_domain", task=m["training_task"],
                        num_envs=512, seconds=30, seed={55: 214, 56: 215}[k],
                        overrides=[s for s in m["training_overrides"] if s.startswith("env.")])
                 for k, m in models.items()}
    counts = {k: validate_auxiliary(originals[k], reports[k], models[k]["candidate"])
              for k in models}
    assert counts[55] == 506
    unchanged = models[56]["source_hashes"]
    assert len(unchanged) == 331
    assert all(sha(Path(models[56]["frozen_root"]) / p) == h for p, h in unchanged.items())
    assert all(sha(root / p) == h for p, h in unchanged.items())
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assert all(sha(frozen / p) == h for p, h in unchanged.items())
    copied = {}
    for k in (55, 56):
        copied[k] = frozen / f"outputs/robust_inputs/auxiliary_candidate{k}.pt"
        shutil.copy2(models[k]["candidate"], copied[k])
        assert sha(copied[k]) == models[k]["candidate_sha256"]
        shutil.copy2(manifests[k], output / f"reference{k}_manifest.json")
        shutil.copy2(report_paths[k], output / f"reference{k}_auxiliary.json")
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert all(sha(usd) == sha(p / "frozen/outputs/robust_inputs/base_plus1kg.usd")
               for p in runs.values())
    jobs = [dict(name="parent55_seed215", policy=55, reference=56,
                 case=control_case(originals[56], usd, "support_clearance_small_step", 215)),
            dict(name="candidate56_seed214", policy=56, reference=55,
                 case=control_case(originals[55], usd, "support_yaw_small_step", 214))]
    manifest = dict(status="evaluating", candidate=str(copied[56]),
        candidate_sha256=args.checkpoint_sha256, parent55_sha256=MODEL55,
        reference_manifest_sha256={str(k): sha(v) for k, v in manifests.items()},
        reference_report_sha256={str(k): sha(v) for k, v in report_paths.items()},
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                              text=True).strip(),
        source_hashes=hashes, unchanged_reference56_source_hashes=unchanged,
        cases=jobs, results=[], no_training=True, accepted=False, hardware_qualified=False,
        recovery_enabled=False, scope=__doc__)

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    comparisons = []
    try:
        for job in jobs:
            name, policy, reference = job["name"], job["policy"], job["reference"]
            path = output / (name + ".json")
            command = evaluation_command(sys.executable, job["case"], copied[policy], path,
                                         noise=False)
            manifest.update(current_job=name, current_command=command)
            save()
            with path.with_suffix(".log").open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            observed = json.loads(path.read_text())
            count = validate_auxiliary(job["case"], observed, copied[policy])
            assert observed["initial_domain"] == reports[reference]["initial_domain"]
            a, b = ((observed, reports[reference]) if policy == 55
                    else (reports[reference], observed))
            pairs = [dict(env=x["index"], parent55=x, candidate56=y) for x, y in
                     zip(a["per_environment"], b["per_environment"], strict=True)]
            comparisons.append(dict(name=name, seed=job["case"]["seed"], attempts=512,
                parent55_passed=count if policy == 55 else counts[55],
                candidate56_passed=counts[56] if policy == 55 else count,
                parent55_survivors=a["survivors"], candidate56_survivors=b["survivors"],
                actual_domain_identical=True, exact_full_state_pairing_claimed=False,
                pairs=pairs, accepted=False))
            manifest["results"].append(dict(name=name, passed=count, attempts=512,
                                             report_sha256=sha(path)))
            save()
        comparison = output / "comparison.json"
        comparison.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        manifest["comparison_sha256"] = sha(comparison)
        assert all(sha(p) == manifest["reference_manifest_sha256"][str(k)]
                   for k, p in manifests.items())
        assert all(sha(p) == manifest["reference_report_sha256"][str(k)]
                   for k, p in report_paths.items())
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        assert all(sha(copied[k]) == models[k]["candidate_sha256"] for k in copied)
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
