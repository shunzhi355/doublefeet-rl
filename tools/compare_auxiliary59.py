"""Three full512 old-cohort evaluations plus preserved217 for the matched59 control.

Compare every candidate59 outcome with both57 and58r2, including new failures.
Seed217 uses the already completed59 v7 report;57/58r2 references used v8.
Native config tests isolate that task difference to the unused evaluation reward.
Require identical recorded domains, but never claim exact future-state/RNG replay.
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
from tools.compare_auxiliary58 import (
    MANIFEST57,
    MODEL57,
    SCOPES,
    control_case,
)
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

SOURCE59 = "78aff41ef69da965cf9421876ed64e2852d5b75a"
MANIFEST58 = "dc87fffdda63324783f1390b81d376c163b5baa8ee72a47d5a5e52440799976d"
MODEL58 = "8bee1189151df0dead87d17b4b1e4f05b58f8a2b18d6feb1e42416dbf54350ad"
AUX58 = "3f4140983210abf87ca2182ccfb1cc58e8b3ea74a4b2391ec0608f3c52aae1f5"
COMPARISON58 = "217bd5edcf4c782eca426155832ce5a8ef6215b67064cc5942064a1a88e124a1"
SEEDS = (217, 216, 215, 214)
PROFILES = {seed: profile for profile, seed in SCOPES}
COUNTS57 = {217: 510, 216: 512, 215: 509, 214: 510}
COUNTS58 = {217: 510, 216: 511, 215: 510, 214: 510}


def verify_217_task_bridge(case59, case58):
    """Only reward-task identity and relocated asset paths may differ."""
    a, b = copy.deepcopy(case59), copy.deepcopy(case58)
    key = "env.scene.robot.spawn.usd_path="
    for case, profile, task in (
        (a, "support_yaw10_matched_control", "DoubleFeet-SupportYawMemoryWalk-v7"),
        (b, "support_yaw15_small_step", "DoubleFeet-SupportYaw15MemoryWalk-v8"),
    ):
        if (case["seed"], case["num_envs"], case["seconds"], case["task"]) != (
                217, 512, 30, task):
            raise ValueError("Only complete217 reward-task bridge is allowed")
        if sum(x.startswith(key) for x in case["overrides"]) != 1:
            raise ValueError("Exactly one explicit payload is required")
        _, setup = training_setup(profile, Path("PAYLOAD"))
        expected = [s for s in [*setup, *policy_noise_overrides(2)] if s.startswith("env.")]
        normalized = [key+"PAYLOAD" if x.startswith(key) else x for x in case["overrides"]]
        if normalized != expected:
            raise ValueError("No environment change is allowed in the217 bridge")
        case["overrides"] = normalized
    a["task"] = b["task"]
    if a != b:
        raise ValueError("Only task reward identity and payload location may differ")


def compare_all(seed, reports):
    if seed not in SEEDS or set(reports) != {57, 58, 59}:
        raise ValueError("Require all three policies and a preregistered seed")
    for r in reports.values():
        if [e["index"] for e in r["per_environment"]] != list(range(512)):
            raise ValueError("Retain every512 outcome in its original order")
    if not (reports[57]["initial_domain"] == reports[58]["initial_domain"]
            == reports[59]["initial_domain"]):
        raise ValueError("Recorded actual domain mismatch")
    pairs = [dict(env=i, **{f"policy{k}": reports[k]["per_environment"][i]
                           for k in (57, 58, 59)}) for i in range(512)]
    return dict(seed=seed, attempts=512,
        passed={str(k): sum(not e["stage_failures"] for e in r["per_environment"])
                for k, r in reports.items()},
        survivors={str(k): r["survivors"] for k, r in reports.items()}, pairs=pairs,
        recorded_domain_identical=True, exact_full_state_rng_pairing_claimed=False,
        task_reward_bridge=(seed == 217), accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--reference59-manifest-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--reference59-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(not re.fullmatch(r"[a-f0-9]{64}", x)
            for x in (args.reference59_manifest_sha256, args.checkpoint_sha256,
                      args.reference59_report_sha256)):
        parser.error("Fresh run and explicitly reviewed SHA256 values required")
    root = Path(__file__).resolve().parents[1]
    run59 = root/"outputs/robust59_support_yaw10_matched_control_20261027"
    aux58 = root/"outputs/aux58r2_four_seed_controls_20261027"
    paths = {"59": run59/"manifest.json", "58": aux58/"reference58_manifest.json",
             "57": aux58/"reference57_manifest.json", "aux58": aux58/"manifest.json",
             "aux57": aux58/"referenceaux57_manifest.json"}
    expected = {"59": args.reference59_manifest_sha256, "58": MANIFEST58,
                "57": MANIFEST57, "aux58": AUX58,
                "aux57": "604f490574ac528609aa2262b250cd13d922172e0fc446edd21bd52c01848285"}
    assert all(sha(p) == expected[k] for k, p in paths.items())
    manifests = {k: json.loads(p.read_text()) for k, p in paths.items()}
    assert all(m["status"] == "awaiting_analysis" for m in manifests.values())
    m, a = manifests["59"], manifests["aux58"]
    assert m["source_commit"] == SOURCE59 and len(m["source_hashes"]) == 368
    assert m["arguments"]["profile"] == "support_yaw10_matched_control"
    assert m["training_task"] == "DoubleFeet-SupportYawMemoryWalk-v7"
    assert (m["training_seed"], m["training_num_envs"], m["arguments"]["iterations"]) == (
        117, 512, 600)
    assert m["parent_manifest_sha256"] == MANIFEST57 and m["resume_sha256"] == MODEL57
    assert sha(m["candidate"]) == m["candidate_sha256"] == args.checkpoint_sha256
    assert sha(manifests["57"]["candidate"]) == MODEL57
    assert sha(manifests["58"]["candidate"]) == MODEL58
    assert a["comparison_sha256"] == sha(aux58/"comparison.json") == COMPARISON58
    assert all(sha(Path(m["frozen_root"])/p) == sha(root/p) == h
               for p, h in m["source_hashes"].items())
    originals, references, report_paths = {}, {}, {}
    for seed in SEEDS:
        references[seed] = {}
        for policy in (57, 58):
            jobname = "parent57_seed217" if seed == 217 else f"candidate58_seed{seed}"
            job = next(j for j in a["cases"] if j["name"] == jobname)
            observed_here = (policy, seed) == (57, 217) or (policy == 58 and seed != 217)
            if observed_here:
                p = aux58/(jobname+".json")
                h = next(x["report_sha256"] for x in a["results"] if x["name"] == jobname)
                case, cp = job["case"], (a["candidate"] if policy == 58 else str(
                    aux58/"frozen/outputs/robust_inputs/auxiliary_candidate57.pt"))
            else:
                p = aux58/f"reference_seed{seed}.json"
                h = a["reference_report_sha256"][str(seed)]
                if seed in (214, 215):
                    case = next(j["case"] for j in manifests["aux57"]["cases"]
                                if j["name"] == f"candidate57_seed{seed}")
                    cp = manifests["aux57"]["candidate"]
                else:
                    previous = manifests[str(policy)]
                    case = dict(name="auxiliary_training_domain", task=previous["training_task"],
                        num_envs=512, seconds=30, seed=seed,
                        overrides=[s for s in previous["training_overrides"]
                                   if s.startswith("env.")])
                    cp = previous["candidate"]
            assert sha(p) == h
            report = json.loads(p.read_text())
            assert validate_auxiliary(case, report, cp) == (
                COUNTS57 if policy == 57 else COUNTS58)[seed]
            references[seed][policy] = report
            report_paths[f"{policy}_seed{seed}"] = p
            if policy == 58:
                originals[seed] = case
    current = run59/"frozen/outputs/iterations"/run59.name/"evaluation.json"
    assert sha(current) == args.reference59_report_sha256
    case217 = dict(name="auxiliary_training_domain", task=m["training_task"], num_envs=512,
        seconds=30, seed=217,
        overrides=[s for s in m["training_overrides"] if s.startswith("env.")])
    report217 = json.loads(current.read_text())
    validate_auxiliary(case217, report217, m["candidate"])
    verify_217_task_bridge(case217, originals[217])
    references[217][59] = report217
    comparison217 = compare_all(217, references[217])
    output = root/"outputs"/args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assert all(sha(frozen/p) == h for p, h in m["source_hashes"].items())
    candidate = frozen/"outputs/robust_inputs/auxiliary_candidate59.pt"
    shutil.copy2(m["candidate"], candidate)
    assert sha(candidate) == args.checkpoint_sha256
    usd = frozen/"outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == sha(Path(m["frozen_root"])/"outputs/robust_inputs/base_plus1kg.usd")
    for k, p in paths.items():
        shutil.copy2(p, output/f"reference{k}_manifest.json")
    report_paths["59_seed217"] = current
    for k, p in report_paths.items():
        shutil.copy2(p, output/f"reference{k}.json")
    shutil.copy2(aux58/"comparison.json", output/"reference58_comparison.json")
    jobs = [dict(name=f"candidate59_seed{s}", seed=s,
                 case=control_case(originals[s], usd, PROFILES[s], s)) for s in (216, 215, 214)]
    manifest = dict(status="evaluating", source_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(), source_hashes=hashes,
        unchanged_reference59_source_hashes=m["source_hashes"], candidate=str(candidate),
        candidate_sha256=args.checkpoint_sha256, reference_manifest_sha256=expected,
        reference_report_sha256={k: sha(p) for k, p in report_paths.items()},
        reused217_case=case217, cases=jobs, results=[], new_evaluation_attempts=1536,
        total_candidate_comparison_attempts=2048, no_training=True, accepted=False,
        hardware_qualified=False, recovery_enabled=False, scope=__doc__)

    def save():
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    comparisons = [comparison217]
    save()
    try:
        for job in jobs:
            path = output/(job["name"]+".json")
            command = evaluation_command(sys.executable, job["case"], candidate, path, noise=False)
            manifest.update(current_job=job["name"], current_command=command)
            save()
            with path.with_suffix(".log").open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            observed = json.loads(path.read_text())
            count = validate_auxiliary(job["case"], observed, candidate)
            references[job["seed"]][59] = observed
            comparisons.append(compare_all(job["seed"], references[job["seed"]]))
            manifest["results"].append(dict(name=job["name"], passed=count, attempts=512,
                                             report_sha256=sha(path)))
            save()
        comparison = output/"comparison.json"
        comparison.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        manifest["comparison_sha256"] = sha(comparison)
        assert all(sha(p) == expected[k] for k, p in paths.items())
        assert all(sha(p) == manifest["reference_report_sha256"][k]
                   for k, p in report_paths.items())
        assert all(sha(frozen/p) == h for p, h in hashes.items())
        assert sha(candidate) == args.checkpoint_sha256
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
