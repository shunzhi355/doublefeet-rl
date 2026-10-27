"""All2048 exposed controls for61; retain all five policies without gate changes.

Only216/215/214 are newly evaluated. Seed217 reuses the single terminal training
evaluation. All original57/58r2/59/60 reports and full2048 quadruples are checked.
61 versus59 uses the same environment/task;60seed217 has its documented v9
reward-only task bridge. No training, independent qualification or future-RNG claim.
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
from tools.compare_auxiliary58 import MANIFEST57, MODEL57, control_case
from tools.compare_auxiliary59 import PROFILES, SEEDS
from tools.compare_auxiliary60 import (
    compare_four,
    verify_217_task_bridge,
)
from tools.compare_auxiliary60 import (
    historical_reports as reports_through59,
)
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

SOURCE61 = "214297d2af8d4c157c43f5646d8e9eeca5dd862c"
AUX60 = "0a0679d19c710bfc4138d96f1ff375efab2921a506f63089842dad492e0b00d8"
COMPARISON60 = "c6ca133f8ab4dba05c4f4c234df9dfd76d0462bc47783b97279f2864b7bfcc97"
MANIFEST60 = "29f8ff918632965d384a5e8630e5b985e07857e22add3157839ce038cd28703a"
MODEL60 = "9c75ad3ce026919316dfeef9b372616c3fdf639cfe751aba5b65bd4c65f27228"
COUNTS60 = {217: 508, 216: 510, 215: 509, 214: 508}


def normalized(case):
    result = copy.deepcopy(case)
    key = "env.scene.robot.spawn.usd_path="
    if sum(x.startswith(key) for x in result["overrides"]) != 1:
        raise ValueError("Exactly one payload required")
    result["overrides"] = [key + "PAYLOAD" if x.startswith(key) else x for x in result["overrides"]]
    return result


def verify_217_same_domain(case61, case59):
    for case, profile in (
        (case61, "exploration03_small_step"),
        (case59, "support_yaw10_matched_control"),
    ):
        if (case["seed"], case["num_envs"], case["seconds"], case["task"]) != (
            217,
            512,
            30,
            "DoubleFeet-SupportYawMemoryWalk-v7",
        ):
            raise ValueError("Require complete217 unchanged v7 environment")
        _, setup = training_setup(profile, Path("PAYLOAD"))
        expected = [x for x in [*setup, *policy_noise_overrides(2)] if x.startswith("env.")]
        if normalized(case)["overrides"] != expected:
            raise ValueError("No environment setting change allowed")
    if normalized(case61) != normalized(case59):
        raise ValueError("Only relocated payload may differ")


def compare_five(seed, reports):
    if seed not in SEEDS or set(reports) != {57, 58, 59, 60, 61}:
        raise ValueError("Require all five policies and original seed")
    for r in reports.values():
        if [e["index"] for e in r["per_environment"]] != list(range(512)):
            raise ValueError("Retain all512 environments in original order")
        if r["initial_domain"] != reports[59]["initial_domain"]:
            raise ValueError("Recorded domain mismatch")
    return dict(
        seed=seed,
        attempts=512,
        passed={
            str(k): sum(not e["stage_failures"] for e in r["per_environment"])
            for k, r in reports.items()
        },
        survivors={str(k): r["survivors"] for k, r in reports.items()},
        pairs=[
            dict(
                env=i,
                **{f"policy{k}": reports[k]["per_environment"][i] for k in (57, 58, 59, 60, 61)},
            )
            for i in range(512)
        ],
        recorded_domain_identical=True,
        exact_full_state_rng_pairing_claimed=False,
        task_reward_bridge=(seed == 217),
        task_reward_bridge_only_policy60=(seed == 217),
        accepted=False,
    )


def historical_reports(aux):
    """Read all immutable reports through60; recompute all2048 stored quadruples."""
    reports, originals, paths = reports_through59(aux.parent / "aux59_three_seed_controls_20261027")
    assert sha(aux / "manifest.json") == AUX60
    a = json.loads((aux / "manifest.json").read_text())
    assert a["status"] == "awaiting_analysis" and a["candidate_sha256"] == MODEL60
    assert a["source_commit"] == "ffbb71c0c1e3bd98ca02f7cc416e45c3cf4a0718"
    assert sha(aux / "comparison.json") == a["comparison_sha256"] == COMPARISON60
    assert all(sha(aux / n) == h for n, h in a["reference_file_sha256"].items())
    assert sha(aux / "reference60_manifest.json") == MANIFEST60
    m = json.loads((aux / "reference60_manifest.json").read_text())
    assert m["candidate_sha256"] == MODEL60
    assert len(a["cases"]) == len(a["results"]) == 3
    paths.update(
        {
            "referenceaux60_manifest.json": aux / "manifest.json",
            "reference60_comparison.json": aux / "comparison.json",
            "reference60_manifest.json": aux / "reference60_manifest.json",
        }
    )
    for seed in SEEDS:
        if seed == 217:
            case, checkpoint = a["reused217_case"], m["candidate"]
            path = aux / "reference60_seed217.json"
            expected = a["reference_file_sha256"]["reference60_seed217.json"]
            verify_217_task_bridge(case, originals[seed])
        else:
            name = f"candidate60_seed{seed}"
            case = next(j["case"] for j in a["cases"] if j["name"] == name)
            assert normalized(case) == normalized(originals[seed])
            checkpoint, path = a["candidate"], aux / (name + ".json")
            expected = next(r["report_sha256"] for r in a["results"] if r["name"] == name)
        assert sha(path) == expected
        report = json.loads(path.read_text())
        assert validate_auxiliary(case, report, checkpoint) == COUNTS60[seed]
        reports[seed][60] = report
        paths[f"reference60_seed{seed}.json"] = path
    assert [compare_four(s, reports[s]) for s in SEEDS] == json.loads(
        (aux / "comparison.json").read_text()
    )
    return reports, originals, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--reference61-manifest-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--reference61-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(
        not re.fullmatch(r"[a-f0-9]{64}", x)
        for x in (
            args.reference61_manifest_sha256,
            args.checkpoint_sha256,
            args.reference61_report_sha256,
        )
    ):
        parser.error("Fresh name and explicitly reviewed hashes required")
    root = Path(__file__).resolve().parents[1]
    run = root / "outputs/robust61_exploration03_small_step_20261027"
    mp = run / "manifest.json"
    assert sha(mp) == args.reference61_manifest_sha256
    m = json.loads(mp.read_text())
    assert m["status"] == "awaiting_analysis" and m["source_commit"] == SOURCE61
    assert m["arguments"]["profile"] == "exploration03_small_step"
    assert m["training_task"] == "DoubleFeet-SupportYawMemoryWalk-v7"
    assert (m["training_seed"], m["training_num_envs"], m["arguments"]["iterations"]) == (
        117,
        512,
        600,
    )
    assert m["parent_manifest_sha256"] == MANIFEST57 and m["resume_sha256"] == MODEL57
    assert sha(m["candidate"]) == m["candidate_sha256"] == args.checkpoint_sha256
    assert len(m["source_hashes"]) == 396 and all(
        sha(Path(m["frozen_root"]) / p) == sha(root / p) == h for p, h in m["source_hashes"].items()
    )
    reports, originals, paths = historical_reports(
        root / "outputs/aux60_three_seed_controls_20261027"
    )
    case217 = dict(
        name="auxiliary_training_domain",
        task=m["training_task"],
        num_envs=512,
        seconds=30,
        seed=217,
        overrides=[x for x in m["training_overrides"] if x.startswith("env.")],
    )
    verify_217_same_domain(case217, originals[217])
    rp = run / "frozen/outputs/iterations" / run.name / "evaluation.json"
    assert sha(rp) == args.reference61_report_sha256
    r = json.loads(rp.read_text())
    validate_auxiliary(case217, r, m["candidate"])
    reports[217][61] = r
    comparisons = [compare_five(217, reports[217])]
    paths.update({"reference61_manifest.json": mp, "reference61_seed217.json": rp})
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    candidate = frozen / "outputs/robust_inputs/auxiliary_candidate61.pt"
    shutil.copy2(m["candidate"], candidate)
    assert sha(candidate) == args.checkpoint_sha256
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == sha(Path(m["frozen_root"]) / "outputs/robust_inputs/base_plus1kg.usd")
    for name, p in paths.items():
        shutil.copy2(p, output / name)
    jobs = [
        dict(
            name=f"candidate61_seed{s}",
            seed=s,
            case=control_case(originals[s], usd, PROFILES[s], s),
        )
        for s in (216, 215, 214)
    ]
    manifest = dict(
        status="evaluating",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        unchanged_reference61_source_hashes=m["source_hashes"],
        candidate=str(candidate),
        candidate_sha256=args.checkpoint_sha256,
        reference_file_sha256={n: sha(p) for n, p in paths.items()},
        reused217_case=case217,
        cases=jobs,
        results=[],
        new_evaluation_attempts=1536,
        total_candidate_comparison_attempts=2048,
        no_training=True,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        scope=__doc__,
    )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for job in jobs:
            p = output / (job["name"] + ".json")
            command = evaluation_command(sys.executable, job["case"], candidate, p, noise=False)
            manifest.update(current_job=job["name"], current_command=command)
            save()
            with p.with_suffix(".log").open("x", encoding="utf-8") as stream:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            r = json.loads(p.read_text())
            count = validate_auxiliary(job["case"], r, candidate)
            reports[job["seed"]][61] = r
            comparisons.append(compare_five(job["seed"], reports[job["seed"]]))
            manifest["results"].append(
                dict(name=job["name"], passed=count, attempts=512, report_sha256=sha(p))
            )
            save()
        cp = output / "comparison.json"
        cp.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        manifest["comparison_sha256"] = sha(cp)
        assert all(sha(p) == manifest["reference_file_sha256"][n] for n, p in paths.items())
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        assert sha(candidate) == args.checkpoint_sha256
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
