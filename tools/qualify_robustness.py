"""Frozen, serial, first-episode holdout audit. Never trains or promotes a model.

The explicitly reviewed3500/3600 blocks each permit only one selected candidate.
3500 is permanently exposed by round50;3600 is a separate planned block whose
prior-use/claim inventory must be checked before first use.
Numeric success is necessary, not sufficient: external replay/impact review and
deployment interface checks remain separate. Recovery is not qualified here.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from tools.diagnose_robustness import diagnostic_plan
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source, observation_task


def holdout_plan(usd, *, memory=False, seed_block=3500):
    if type(seed_block) is not int or seed_block not in (3500, 3600):
        raise ValueError("Only explicitly reviewed3500 or3600 seed blocks are supported")
    result = []

    def add(name, task, seed, seconds, count, extra=(), *, yaw=0.0):
        line = "LineFollow" in task
        settings = overrides(
            usd,
            2.5,
            line=line,
            yaw=yaw,
            overflow_weight=200,
            far_consistency_gate=0.35,
            direction_filter=True,
        )
        effective = dict(item.split("=", 1) for item in [*settings, *extra])
        result.append(
            {
                "name": name,
                "task": task,
                "seed": seed,
                "seconds": seconds,
                "num_envs": count,
                "minimum_laps": (4 if seconds >= 600 else 1) if line else 0,
                "overrides": [k + "=" + v for k, v in effective.items()],
            }
        )

    walk, line = "DoubleFeet-CommandWalk-v2", "DoubleFeet-LineFollow-v2"
    for i, yaw in enumerate((0.0, 0.08, -0.08)):
        add(f"nominal_walk_{i}", walk, 3501 + i, 30, 16, yaw=yaw)
    for i in range(8):
        add(f"nominal_line_{i}", line, 3511 + i, 150, 8)
    add("nominal_long", line, 3521, 600, 8)
    offset = [
        'env.events.reset_base.params={"lateral_range":0.03,"yaw_range":0.16,"randomize":True}'
    ]
    for i in range(2):
        add(f"offset_{i}", line, 3531 + i, 150, 8, offset)
        add(f"noise2x_{i}", line, 3541 + i, 150, 8, policy_noise_overrides(2))
    factors = diagnostic_plan(usd)
    for i, case in enumerate(factors):
        add("factor_" + case["name"], case["task"], 3551 + i, 30, 16, case["overrides"])
    for i in range(8):
        add(
            f"mixed_line_{i}",
            "DoubleFeet-RobustLineFollow-v3",
            3571 + i,
            150,
            8,
            policy_noise_overrides(2),
        )
    for i, name in enumerate(("friction_low", "friction_high")):
        # Factor definitions include walk-command keys; select only domain overrides.
        factor = next(c for c in factors if c["name"] == name)
        domain = [
            s
            for s in factor["overrides"]
            if s.startswith(("env.events.", "env.actions.", "env.observations."))
        ]
        add(name + "_line", "DoubleFeet-RobustLineFollow-v3", 3581 + i, 150, 8, domain)
    add("mixed_long", "DoubleFeet-RobustLineFollow-v3", 3591, 600, 8, policy_noise_overrides(2))
    for case in result:
        case["task"] = observation_task(case["task"], memory=memory)
        case["seed"] += seed_block - 3500
    return result


def validate_selection(manifest, checkpoint):
    if manifest.get("status") != "awaiting_analysis":
        raise ValueError("Require a completed, reviewed development run")
    if manifest.get("candidate_sha256") != sha(checkpoint):
        raise ValueError("Selection does not match the candidate bytes")
    rows = {r["name"]: r for r in manifest["results"]}
    for name in ("mixed_walk", "nominal_walk", "mixed_line", "nominal_line"):
        row = rows.get("after_" + name)
        if not row or row["passed"] != row["attempts"] or row["attempts"] <= 0:
            raise ValueError("Do not consume holdout seeds before all development gates pass")


def claim_holdout(root, name, checksum, seed_block=3500):
    """Never silently reuse the frozen block for a later selection after seeing its results."""
    if type(seed_block) is not int or seed_block not in (3500, 3600):
        raise ValueError("Only explicitly reviewed3500 or3600 seed blocks are supported")
    claim = root / f"outputs/robust_holdout_{seed_block}_claim.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "experiment": name,
                "candidate_sha256": checksum,
                "reserved_block": [seed_block, seed_block + 99],
                "semantics": "Single selection only; even an interrupted audit retains this claim. "
                "A later selected model requires a newly reviewed seed block.",
            },
            stream,
        )
    return claim


def assess(case, report, checkpoint):
    expected = {
        "task": case["task"],
        "seed": case["seed"],
        "checkpoint": str(checkpoint),
        "num_envs": case["num_envs"],
        "requested_seconds": case["seconds"],
        "observations_corruption": True,
        "policy_deterministic": True,
        "overrides": case["overrides"],
    }
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Holdout report provenance mismatch")
    passed = passed_starts(case, report)
    if case["minimum_laps"]:
        laps = report.get("full_laps", [])
        if len(laps) != case["num_envs"] or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in laps
        ):
            raise ValueError("Missing per-start continuous lap counts")
        for i, row in enumerate(report.get("per_environment", [])):
            otherwise_pass = (
                not row["line_failures"]
                and not report["first_episode_failures"][i]
                and report["first_episode_seconds"][i] >= case["seconds"] - 1e-3
            )
            if otherwise_pass and laps[i] < case["minimum_laps"]:
                passed -= 1
    return {"name": case["name"], "passed": passed, "attempts": case["num_envs"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--distributed-payload-set", type=Path)
    p.add_argument("--distributed-development-review", type=Path)
    p.add_argument("--distributed-development-review-sha256")
    p.add_argument("--seed-block", type=int, choices=(3500, 3600), default=3500,
                   help="Single-use reviewed block;3500 already exposed,3600 requires new review")
    args = p.parse_args()
    distributed_args = (
        args.distributed_payload_set, args.distributed_development_review,
        args.distributed_development_review_sha256,
    )
    if any(distributed_args) and (not all(distributed_args) or args.seed_block != 3600):
        p.error("Distributed payloads require all asset/review arguments and explicit3600 block")
    if not args.name.replace("_", "").replace("-", "").isalnum():
        p.error("Unique safe output name required")
    development = json.loads(args.development_manifest.read_text())
    validate_selection(development, args.checkpoint)
    distributed = None
    if args.distributed_payload_set:
        from tools.distributed_qualification import verify_readiness

        distributed = verify_readiness(
            args.development_manifest, args.distributed_development_review,
            args.distributed_development_review_sha256, args.distributed_payload_set,
        )
    # Verify original reports, not just the mutable summary counters.
    rows = {r["name"]: r for r in development["results"]}
    for case in development["cases"]:
        name = "after_" + case["name"]
        report_path = args.development_manifest.parent / (name + ".json")
        if sha(report_path) != rows[name]["report_sha256"]:
            raise ValueError("Development report changed: " + name)
        data = json.loads(report_path.read_text())
        checked = assess(
            {**case, "minimum_laps": 1 if "LineFollow" in case["task"] else 0},
            data,
            Path(development["candidate"]),
        )
        if checked["passed"] != checked["attempts"]:
            raise ValueError("Development summary contradicts original report: " + name)
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    model = frozen / "outputs/robust_inputs/selected_candidate.pt"
    shutil.copy2(args.checkpoint, model)
    shutil.copy2(args.development_manifest, output / "development_manifest.json")
    memory = development.get("observation_contract") == "v5_requested_action_memory_270"
    cases = holdout_plan(frozen / "outputs/robust_inputs/base_plus1kg.usd", memory=memory,
                        seed_block=args.seed_block)
    if distributed is not None:
        from tools.distributed_qualification import CASE_NAMES, distributed_plan

        assets = frozen / "outputs/distributed_qualification_assets"
        assets.mkdir()
        for asset_name, digest, metadata_digest in zip(
            CASE_NAMES, distributed["payload_sha256"], distributed["metadata_sha256"], strict=True
        ):
            for suffix in (".usd", ".json"):
                source = args.distributed_payload_set / (asset_name + suffix)
                shutil.copy2(source, assets / source.name)
            assert sha(assets / (asset_name + ".usd")) == digest
            assert sha(assets / (asset_name + ".json")) == metadata_digest
        cases = distributed_plan(assets, holdout_plan, seed_block=args.seed_block)
        shutil.copy2(args.distributed_development_review, output / "development_raw_review.json")
        with (output / "distributed_readiness.json").open("x") as stream:
            json.dump(distributed, stream, indent=2, allow_nan=False)
            stream.write("\n")
    claim = claim_holdout(root, args.name, sha(model), args.seed_block)
    manifest = {
        "status": "evaluating",
        "candidate": str(model),
        "candidate_sha256": sha(model),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_hashes": hashes,
        "observation_contract": development.get("observation_contract", "v2_scaled_220"),
        "cases": cases,
        "results": [],
        "development_manifest_sha256": sha(args.development_manifest),
        "holdout_claim": str(claim),
        "holdout_claim_sha256": sha(claim),
        "seed_block": args.seed_block,
        "accepted": False,
        "recovery_qualified": False,
        "hardware_qualified": False,
    }
    if distributed is not None:
        manifest.update(
            distributed_payloads=distributed,
            scope="One frozen candidate, all3 predeclared inertia/CoM estimates. "
            "Each retains all38 original cases/416 starts, including two600s runs. "
            "1248 starts use paired seeds across assets, not1248 statistically independent trials. "
            "One3600 seed claim covers the complete set. No hardware or recovery qualification.",
        )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for case in cases:
            manifest["current_job"] = case["name"]
            report = output / (case["name"] + ".json")
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.evaluate_policy",
                "--task",
                case["task"],
                "--checkpoint",
                str(model),
                "--seed",
                str(case["seed"]),
                "--num-envs",
                str(case["num_envs"]),
                "--seconds",
                str(case["seconds"]),
                "--observation-noise",
                "--output",
                str(report),
            ]
            for setting in case["overrides"]:
                command += ["--override", setting]
            motion = output / (case["name"] + "_motion.npz")
            if distributed is not None:
                command += ["--initial-state-audit", "--motion-trace", str(motion)]
            manifest["current_command"] = command
            save()
            with report.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            row = assess(case, json.loads(report.read_text()), model)
            receipt = {**row, "report_sha256": sha(report)}
            if distributed is not None:
                receipt["motion_sha256"] = sha(motion)
            manifest["results"].append(receipt)
            save()
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        manifest.update(
            status="awaiting_analysis",
            all_numeric_pass=all(r["passed"] == r["attempts"] for r in manifest["results"]),
        )
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
