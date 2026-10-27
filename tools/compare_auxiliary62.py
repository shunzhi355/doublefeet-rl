"""Fixed nine full-cohort evaluations for the62 matched pair; never qualify/train.

Reuse both terminal218 reports. Evaluate61 once on218 and both62 endpoints on all
four original cohorts217/216/215/214. All512 records retained, no failed subsets,
noiseOFF exactly as historical auxiliary. Formal noisy evaluations are separate.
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
from tools.compare_auxiliary61 import normalized
from tools.finish_robust_evaluation52 import evaluation_command
from tools.refine_payload import policy_noise_overrides
from tools.trace_auxiliary61 import MODELS, SEEDS, references, trace_case
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

SOURCE = "e76508fdca1398f6a6e796dd36fc4828cbeae4d8"
PARENT_MANIFEST = "fce7d1a8c42b6a3ea1084fd2cd4c460617983c25e2c208aa63589922a69260d5"
PROFILES = {"62a": "soft_landing_matched_control", "62b": "soft_landing_small_step"}
TASKS = {"62a": "DoubleFeet-SupportYawMemoryWalk-v7", "62b": "DoubleFeet-SoftLandingMemoryWalk-v10"}


def verify_new_case(case, version):
    """Permit only the existing v10 unused reward bridge, not physics/sensor changes."""
    if version not in TASKS:
        raise ValueError("Only the two explicitly matched62 arms")
    if (case["task"], case["num_envs"], case["seconds"], case["seed"]) != (
        TASKS[version],
        512,
        30,
        218,
    ):
        raise ValueError("Require complete original512env30s terminal218 case")
    _, setup = training_setup(PROFILES[version], Path("PAYLOAD"))
    expected = [x for x in [*setup, *policy_noise_overrides(2)] if x.startswith("env.")]
    if normalized(case)["overrides"] != expected:
        raise ValueError("Terminal218 environment settings changed")


def compare_records(seed, reports):
    if seed not in (*SEEDS, 218) or set(reports) != {"61", "62a", "62b"}:
        raise ValueError("All three complete policies required")
    for r in reports.values():
        if [e["index"] for e in r["per_environment"]] != list(range(512)):
            raise ValueError("Retain all512 in their original order")
        if r["initial_domain"] != reports["61"]["initial_domain"]:
            raise ValueError("Recorded domain mismatch")
    return dict(
        seed=seed,
        attempts=512,
        passed={
            v: sum(not e["stage_failures"] for e in r["per_environment"])
            for v, r in reports.items()
        },
        survivors={v: r["survivors"] for v, r in reports.items()},
        pairs=[
            dict(env=i, **{v: r["per_environment"][i] for v, r in reports.items()})
            for i in range(512)
        ],
        recorded_domain_identical=True,
        exact_full_future_state_rng_claimed=False,
        reward_only_task_bridge_for62b=(seed == 218),
        accepted=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    for arm in ("a", "b"):
        for kind in ("manifest", "model", "report"):
            parser.add_argument(f"--{kind}-{arm}-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum() or any(
        not re.fullmatch(r"[0-9a-f]{64}", v) for k, v in vars(args).items() if k != "name"
    ):
        parser.error("Fresh safe name and six reviewed exact hashes required")
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    reference, old_models, historical, originals, paths = references(
        root, require_current_source=False
    )
    manifests, terminal, model_paths, model_hashes, reports = (
        {},
        {},
        {"61": old_models["61"]},
        {"61": MODELS["61"]},
        {s: {"61": historical["61", s]} for s in SEEDS},
    )
    reports[218] = {}
    for arm in ("a", "b"):
        version = "62" + arm
        run = root / "outputs" / f"robust{version}_{PROFILES[version]}_20261027"
        mp = run / "manifest.json"
        assert sha(mp) == getattr(args, f"manifest_{arm}_sha256")
        m = json.loads(mp.read_text())
        assert m["status"] == "awaiting_analysis" and m["source_commit"] == SOURCE
        assert len(m["source_hashes"]) == 420 and all(
            sha(root / n) == sha(Path(m["frozen_root"]) / n) == h
            for n, h in m["source_hashes"].items()
        )
        assert (
            m["training_seed"] == 118
            and m["training_num_envs"] == 512
            and m["arguments"]["iterations"] == 600
        )
        assert (
            m["arguments"]["profile"] == PROFILES[version] and m["training_task"] == TASKS[version]
        )
        assert m["resume_sha256"] == MODELS["61"] and m["parent_manifest_sha256"] == PARENT_MANIFEST
        assert sha(m["candidate"]) == m["candidate_sha256"] == getattr(args, f"model_{arm}_sha256")
        case = dict(
            name="auxiliary_training_domain",
            task=m["training_task"],
            num_envs=512,
            seconds=30,
            seed=218,
            overrides=[x for x in m["training_overrides"] if x.startswith("env.")],
        )
        verify_new_case(case, version)
        rp = run / "frozen/outputs/iterations" / run.name / "evaluation.json"
        assert sha(rp) == getattr(args, f"report_{arm}_sha256")
        r = json.loads(rp.read_text())
        validate_auxiliary(case, r, m["candidate"])
        reports[218][version] = r
        paths[f"reference{version}_manifest.json"] = mp
        paths[f"reference{version}_seed218.json"] = rp
        manifests[version], terminal[version] = m, case
        model_paths[version], model_hashes[version] = Path(m["candidate"]), m["candidate_sha256"]
    assert normalized(terminal["62a"]) == normalized(terminal["62b"]) | {"task": TASKS["62a"]}
    assert reports[218]["62a"]["initial_domain"] == reports[218]["62b"]["initial_domain"]
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    models = {}
    for v, p in model_paths.items():
        models[v] = frozen / "outputs/robust_inputs" / f"auxiliary_model{v}.pt"
        shutil.copy2(p, models[v])
        assert sha(models[v]) == model_hashes[v]
    for name, p in paths.items():
        shutil.copy2(p, output / name)
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
    parent218 = copy.deepcopy(terminal["62a"])
    prefix = "env.scene.robot.spawn.usd_path="
    parent218["overrides"] = [
        prefix + str(usd) if x.startswith(prefix) else x for x in parent218["overrides"]
    ]
    jobs = [dict(name="parent61_seed218", version="61", seed=218, case=parent218)]
    jobs += [
        dict(name=f"candidate{v}_seed{s}", version=v, seed=s, case=trace_case(originals[s], usd))
        for s in SEEDS
        for v in ("62a", "62b")
    ]
    manifest = dict(
        status="evaluating",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        model_hashes=model_hashes,
        models={v: str(p) for v, p in models.items()},
        candidate=str(models["62b"]),
        candidate_sha256=model_hashes["62b"],
        reference_file_sha256={n: sha(p) for n, p in paths.items()},
        reference_aux61_manifest_sha256=sha(
            root / "outputs/aux61_three_seed_controls_20261027/manifest.json"
        ),
        reused_terminal218_cases=terminal,
        cases=jobs,
        results=[],
        new_evaluation_attempts=4608,
        total_candidate_records=5120,
        observations_corruption=False,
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
            command = evaluation_command(
                sys.executable, job["case"], models[job["version"]], p, noise=False
            )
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
            report = json.loads(p.read_text())
            count = validate_auxiliary(job["case"], report, models[job["version"]])
            ref = reports[218]["62a"] if job["seed"] == 218 else historical["61", job["seed"]]
            assert report["initial_domain"] == ref["initial_domain"]
            reports[job["seed"]][job["version"]] = report
            manifest["results"].append(
                dict(
                    name=job["name"],
                    passed=count,
                    attempts=512,
                    survivors=report["survivors"],
                    report_sha256=sha(p),
                )
            )
            save()
        comparison = [compare_records(s, reports[s]) for s in (218, *SEEDS)]
        cp = output / "comparison.json"
        cp.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        manifest["comparison_sha256"] = sha(cp)
        assert all(sha(frozen / n) == h for n, h in hashes.items())
        assert all(sha(p) == model_hashes[v] for v, p in models.items())
        assert all(sha(p) == manifest["reference_file_sha256"][n] for n, p in paths.items())
        assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
