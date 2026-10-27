"""All four512 exposed cohorts for60, with all57/58r2/59/60 outcomes retained.

Three new evaluations216/215/214 plus existing60seed217. Every historical report
and original manifest is pinned through the completed59 auxiliary manifest;
all prior2048 triples are revalidated/recomputed before creating a new output.
Only217 crosses fromv7 tov9, a tested reward-only task bridge. No training,
independent qualification or exact full-future-state/RNG equivalence claim.
"""

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

from tools.compare_auxiliary52 import validate_auxiliary
from tools.compare_auxiliary58 import MANIFEST57, MODEL57, control_case
from tools.compare_auxiliary59 import COUNTS57, COUNTS58, PROFILES, SEEDS, compare_all
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

SOURCE60 = "7a47f1b1233f8df773c6c1490612b0d84baa49e0"
AUX59 = "334590db5703ab183bdc04f1c25689826c6bc2e447be0504c9a43e86d65a0fe5"
COMPARISON59 = "982663490840798c3498b46c5c61ec378120707b9187837cf0cf9895c30ca1b0"
MANIFEST59 = "f0955c2ab77f4671a0cdede0e9db5556c1331feb6d58ebd4225fbe1fc62dd1e2"
MODEL59 = "ea73a4a22b79ebd7803383d5885cd85d8f00aca3f10f6162f2625efe7fb8dd1b"
COUNTS59 = {217: 510, 216: 511, 215: 510, 214: 509}


def verify_217_task_bridge(case60, case59):
    a, b = copy.deepcopy(case60), copy.deepcopy(case59)
    key = "env.scene.robot.spawn.usd_path="
    for case, profile, task in (
        (a, "yaw_change_small_step", "DoubleFeet-YawChangeMemoryWalk-v9"),
        (b, "support_yaw10_matched_control", "DoubleFeet-SupportYawMemoryWalk-v7"),
    ):
        if (case["seed"], case["num_envs"], case["seconds"], case["task"]) != (217, 512, 30, task):
            raise ValueError("Require complete217 reward-only bridge")
        if sum(x.startswith(key) for x in case["overrides"]) != 1:
            raise ValueError("Exactly one payload required")
        _, setup = training_setup(profile, Path("PAYLOAD"))
        expected = [x for x in [*setup, *policy_noise_overrides(2)] if x.startswith("env.")]
        case["overrides"] = [key + "PAYLOAD" if x.startswith(key) else x for x in case["overrides"]]
        if case["overrides"] != expected:
            raise ValueError("No environment setting change allowed")
    a["task"] = b["task"]
    if a != b:
        raise ValueError("Only reward-task and relocated payload may differ")


def compare_four(seed, reports):
    if seed not in SEEDS or set(reports) != {57, 58, 59, 60}:
        raise ValueError("Require four policies and an original seed")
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
                env=i, **{f"policy{k}": reports[k]["per_environment"][i] for k in (57, 58, 59, 60)}
            )
            for i in range(512)
        ],
        recorded_domain_identical=True,
        exact_full_state_rng_pairing_claimed=False,
        task_reward_bridge=(seed == 217),
        accepted=False,
    )


def historical_reports(aux):
    """Validate original plans/gates and all2048 stored triples, with no new simulations."""
    assert sha(aux / "manifest.json") == AUX59
    a = json.loads((aux / "manifest.json").read_text())
    assert a["status"] == "awaiting_analysis" and a["candidate_sha256"] == MODEL59
    assert a["source_commit"] == "b68fd69d07b24fc22262f7052754aadf013cc6e4"
    assert a["comparison_sha256"] == sha(aux / "comparison.json") == COMPARISON59
    refs, paths = (
        {},
        {
            "referenceaux59_manifest.json": aux / "manifest.json",
            "reference59_comparison.json": aux / "comparison.json",
        },
    )
    for key, h in a["reference_manifest_sha256"].items():
        p = aux / f"reference{key}_manifest.json"
        assert sha(p) == h
        refs[key] = json.loads(p.read_text())
        paths[p.name] = p
    assert a["reference_manifest_sha256"]["59"] == MANIFEST59
    assert a["reference_manifest_sha256"]["57"] == MANIFEST57
    assert len(a["cases"]) == len(a["results"]) == 3
    all_reports, originals = {}, {}
    for seed in SEEDS:
        all_reports[seed] = {}
        for policy in (57, 58, 59):
            if policy == 59 and seed != 217:
                name = f"candidate59_seed{seed}"
                job = next(j for j in a["cases"] if j["name"] == name)
                case, checkpoint = job["case"], a["candidate"]
                p = aux / (name + ".json")
                h = next(r["report_sha256"] for r in a["results"] if r["name"] == name)
            elif policy == 59:
                case, checkpoint = a["reused217_case"], refs["59"]["candidate"]
                p = aux / "reference59_seed217.json"
                h = a["reference_report_sha256"]["59_seed217"]
            else:
                prior = refs["aux58"]
                name = "parent57_seed217" if seed == 217 else f"candidate58_seed{seed}"
                job = next(j for j in prior["cases"] if j["name"] == name)
                if (policy, seed) == (57, 217) or (policy == 58 and seed != 217):
                    case = job["case"]
                    checkpoint = (
                        prior["candidate"]
                        if policy == 58
                        else str(
                            PurePosixPath(prior["candidate"]).with_name("auxiliary_candidate57.pt")
                        )
                    )
                elif seed in (214, 215):
                    case = next(
                        j["case"]
                        for j in refs["aux57"]["cases"]
                        if j["name"] == f"candidate57_seed{seed}"
                    )
                    checkpoint = refs["aux57"]["candidate"]
                else:
                    previous = refs[str(policy)]
                    case = dict(
                        name="auxiliary_training_domain",
                        task=previous["training_task"],
                        num_envs=512,
                        seconds=30,
                        seed=seed,
                        overrides=[
                            x for x in previous["training_overrides"] if x.startswith("env.")
                        ],
                    )
                    checkpoint = previous["candidate"]
                p = aux / f"reference{policy}_seed{seed}.json"
                h = a["reference_report_sha256"][f"{policy}_seed{seed}"]
            assert sha(p) == h
            report = json.loads(p.read_text())
            assert (
                validate_auxiliary(case, report, checkpoint)
                == {57: COUNTS57, 58: COUNTS58, 59: COUNTS59}[policy][seed]
            )
            all_reports[seed][policy] = report
            paths[f"reference{policy}_seed{seed}.json"] = p
            if policy == 59:
                originals[seed] = case
    computed = [compare_all(s, all_reports[s]) for s in SEEDS]
    assert computed == json.loads((aux / "comparison.json").read_text())
    return all_reports, originals, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--reference60-manifest-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--reference60-report-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(
        not re.fullmatch(r"[a-f0-9]{64}", x)
        for x in (
            args.reference60_manifest_sha256,
            args.checkpoint_sha256,
            args.reference60_report_sha256,
        )
    ):
        parser.error("Fresh name and explicitly reviewed hashes required")
    root = Path(__file__).resolve().parents[1]
    run = root / "outputs/robust60_yaw_change_small_step_20261027"
    mp = run / "manifest.json"
    assert sha(mp) == args.reference60_manifest_sha256
    m = json.loads(mp.read_text())
    assert m["status"] == "awaiting_analysis" and m["source_commit"] == SOURCE60
    assert m["arguments"]["profile"] == "yaw_change_small_step"
    assert m["training_task"] == "DoubleFeet-YawChangeMemoryWalk-v9"
    assert (m["training_seed"], m["training_num_envs"], m["arguments"]["iterations"]) == (
        117,
        512,
        600,
    )
    assert m["parent_manifest_sha256"] == MANIFEST57 and m["resume_sha256"] == MODEL57
    assert sha(m["candidate"]) == m["candidate_sha256"] == args.checkpoint_sha256
    assert len(m["source_hashes"]) == 386 and all(
        sha(Path(m["frozen_root"]) / p) == sha(root / p) == h for p, h in m["source_hashes"].items()
    )
    reports, originals, paths = historical_reports(
        root / "outputs/aux59_three_seed_controls_20261027"
    )
    case217 = dict(
        name="auxiliary_training_domain",
        task=m["training_task"],
        num_envs=512,
        seconds=30,
        seed=217,
        overrides=[x for x in m["training_overrides"] if x.startswith("env.")],
    )
    verify_217_task_bridge(case217, originals[217])
    rp = run / "frozen/outputs/iterations" / run.name / "evaluation.json"
    assert sha(rp) == args.reference60_report_sha256
    r = json.loads(rp.read_text())
    validate_auxiliary(case217, r, m["candidate"])
    reports[217][60] = r
    comparisons = [compare_four(217, reports[217])]
    paths.update({"reference60_manifest.json": mp, "reference60_seed217.json": rp})
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    candidate = frozen / "outputs/robust_inputs/auxiliary_candidate60.pt"
    shutil.copy2(m["candidate"], candidate)
    assert sha(candidate) == args.checkpoint_sha256
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == sha(Path(m["frozen_root"]) / "outputs/robust_inputs/base_plus1kg.usd")
    for name, p in paths.items():
        shutil.copy2(p, output / name)
    jobs = [
        dict(
            name=f"candidate60_seed{s}",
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
        unchanged_reference60_source_hashes=m["source_hashes"],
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
            reports[job["seed"]][60] = r
            comparisons.append(compare_four(job["seed"], reports[job["seed"]]))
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
