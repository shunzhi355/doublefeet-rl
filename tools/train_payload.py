"""One isolated payload adaptation batch, paired controls and held-out tests.

The payload MUST have passed the native mass/inertia/zero-action probe first.
Never promotes a checkpoint, changes acceptance gates, or automatically retrains.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from tools.validate_stability import CHECKPOINT, CHECKPOINT_SHA256, OVERRIDES


def walk_overrides(usd, yaw=None):
    bounds = [-0.12, 0.12] if yaw is None else [yaw, yaw]
    return [
        "env.rewards.track_ang_vel.params.std=0.08",
        "env.rewards.action_overflow.weight=-100",
        "env.rewards.action_overflow.params.margin=0.8",
        "env.rewards.yaw_error.weight=-1.0",
        "env.commands.base_velocity.ranges.lin_vel_x=[0.06,0.06]",
        "env.commands.base_velocity.ranges.ang_vel_z=" + json.dumps(bounds),
        "env.commands.base_velocity.resampling_time_range=[6.0,10.0]",
        "env.commands.gait.frequency_hz=[1.0,1.0]",
        "env.rewards.forward_error.weight=-1.0",
        "agent.actor.distribution_cfg.std_range=[0.04,0.2]",
        "env.scene.robot.spawn.usd_path=" + str(usd),
    ]


def evaluation_cases(usd, phase):
    if phase not in ("before", "after"):
        raise ValueError("Expected before or after")
    result = []
    selections = [("paired", 2001)]
    if phase == "after":
        selections.append(("holdout", 2101))
    for group, seed in selections:
        for i, yaw in enumerate((0.0, 0.08, -0.08)):
            result.append({
                "name": f"{phase}_{group}_walk_{seed + i}", "group": group,
                "task": "DoubleFeet-CommandWalk-v2", "seed": seed + i,
                "seconds": 30, "num_envs": 16, "overrides": walk_overrides(usd, yaw),
            })
    for seed in ((2011,) if phase == "before" else (2011, 2111, 2112)):
        result.append({
            "name": f"{phase}_line_{seed}", "group": "paired" if seed == 2011 else "holdout",
            "task": "DoubleFeet-LineFollow-v2", "seed": seed,
            "seconds": 150, "num_envs": 8,
            "overrides": [*OVERRIDES, "env.scene.robot.spawn.usd_path=" + str(usd)],
        })
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def passed_starts(case, report):
    """A genuine fall before sampling is a failed control, not a tool failure."""
    n = case["num_envs"]
    durations = report.get("first_episode_seconds", [])
    reasons = report.get("first_episode_failures", [])
    if len(durations) != n or len(reasons) != n:
        raise ValueError("Incomplete first-episode report")
    if not all(math.isfinite(v) and 0 <= v <= case["seconds"] + 1e-3 for v in durations):
        raise ValueError("Invalid first-episode duration")
    rows = report.get("per_environment", [])
    if (not rows and report.get("error") == "No survivors beyond first second"
            and report.get("survivors") == 0
            and all(t <= 1.01 and why for t, why in zip(durations, reasons, strict=True))):
        return 0
    if len(rows) != n:
        raise ValueError("Incomplete per-start report")
    failure_key = "line_failures" if "LineFollow" in case["task"] else "stage_failures"
    passed = 0
    for i, row in enumerate(rows):
        if row["index"] != i:
            raise ValueError("Unexpected environment order")
        passed += (not row[failure_key] and not reasons[i]
                   and durations[i] >= case["seconds"] - 1e-3)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--num-envs", type=int, default=256, choices=(64, 128, 256))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output, usd = args.output.resolve(), args.usd.resolve()
    output.relative_to(root)
    if not 1 <= args.iterations <= 1000:
        parser.error("Choose a bounded 1..1000 update experiment")
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Invalid iteration name")
    iteration_dir = root / "outputs/iterations" / args.name
    if output.exists() or iteration_dir.exists():
        parser.error("Refusing to overwrite an experiment")
    metadata = json.loads(usd.with_suffix(".json").read_text())
    probe = json.loads(args.probe.read_text())
    if not (probe["mass_inertia_verified"] and probe["zero_action_pass"]):
        raise ValueError("Native payload preflight did not pass")
    if probe["usd"] != str(usd) or probe["payload_sha256"] != sha(usd):
        raise ValueError("Probe is not for this exact payload asset")
    if metadata["added_mass_kg"] != 1.0 or metadata["payload_sha256"] != sha(usd):
        raise ValueError("This experiment is explicitly +1kg, not another load")
    checkpoint = root / CHECKPOINT
    if (sha(checkpoint) != CHECKPOINT_SHA256
            or sha(metadata["source_usd"]) != metadata["source_sha256"]):
        raise ValueError("Stable baseline was modified")
    output.mkdir(parents=True, exist_ok=False)
    for source, name in ((usd, "payload.usd"), (usd.with_suffix(".json"), "payload.json"),
                         (args.probe, "runtime_probe.json"), (checkpoint, "model_before.pt")):
        shutil.copy2(source, output / name)
    paths = {root / name for name in ("pyproject.toml", "uv.lock",
                                     "src/doublefeet_rl/assets/data/doublefeet/model.json")}
    for folder in ("src", "tools", "tests"):
        paths.update((root / folder).rglob("*.py"))
    hashes = {str(p.relative_to(root)): sha(p) for p in sorted(paths)}
    with zipfile.ZipFile(output / "source.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            z.write(path, path.relative_to(root))
    manifest = {
        "started_utc": datetime.now(UTC).isoformat(), "status": "baseline_evaluation",
        "name": args.name, "iterations": args.iterations, "training_seed": 68,
        "training_num_envs": args.num_envs, "source_hashes": hashes,
        "baseline_checkpoint": str(checkpoint), "baseline_sha256": CHECKPOINT_SHA256,
        "payload": metadata, "training_overrides": walk_overrides(usd),
        "cases": evaluation_cases(usd, "before") + evaluation_cases(usd, "after"),
        "hardware_qualified": False, "automatically_promoted": False,
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def run(label, command):
        print("START", label, flush=True)
        with (output / (label + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        print("FINISH", label, flush=True)

    def evaluate(case, model):
        name = case["name"]
        report_path = output / (name + ".json")
        command = [sys.executable, "-u", "-m", "tools.evaluate_policy", "--task", case["task"],
                   "--checkpoint", str(model), "--seed", str(case["seed"]),
                   "--seconds", str(case["seconds"]), "--num-envs", str(case["num_envs"]),
                   "--observation-noise", "--output", str(report_path)]
        for override in case["overrides"]:
            command.extend(["--override", override])
        run(name, command)
        report = json.loads(report_path.read_text())
        expected = {"task": case["task"], "checkpoint": str(model), "seed": case["seed"],
                    "requested_seconds": case["seconds"], "num_envs": case["num_envs"],
                    "observations_corruption": True, "policy_deterministic": True,
                    "overrides": case["overrides"]}
        if any(report.get(k) != v for k, v in expected.items()):
            raise ValueError("Evaluation provenance mismatch: " + name)
        return {"name": name, "group": case["group"], "attempts": case["num_envs"],
                "passed": passed_starts(case, report),
                "survivors": report["survivors"], "mean_speed_m_s": report.get("mean_speed_m_s"),
                "speed_rmse_m_s": report.get("speed_rmse_m_s"),
                "cross_track_mean_m": report.get("cross_track_mean_m"),
                "cross_track_p95_m": report.get("cross_track_p95_m")}

    try:
        save()
        with ThreadPoolExecutor(max_workers=2) as pool:
            before = list(pool.map(lambda c: evaluate(c, checkpoint),
                                   evaluation_cases(usd, "before")))
        manifest.update(status="training", before_results=before)
        save()
        command = [sys.executable, "-u", "-m", "tools.train_iteration", "--task",
                   "DoubleFeet-CommandWalk-v2", "--iterations", str(args.iterations),
                   "--num-envs", str(args.num_envs), "--seed", "68", "--name", args.name,
                   "--checkpoint", str(checkpoint), "--eval-seconds", "30"]
        for override in walk_overrides(usd):
            command.extend(["--override", override])
        run("training", command)
        trained = json.loads((iteration_dir / "manifest.json").read_text())
        candidate = Path(trained["checkpoint"])
        shutil.copy2(candidate, output / "model_after.pt")
        manifest.update(status="final_evaluation", candidate_checkpoint=str(candidate),
                        candidate_sha256=sha(candidate))
        save()
        with ThreadPoolExecutor(max_workers=2) as pool:
            after = list(pool.map(lambda c: evaluate(c, candidate), evaluation_cases(usd, "after")))
        manifest.update(status="replay", after_results=after)
        save()
        for phase, model in (("before", checkpoint), ("after", candidate)):
            command = [sys.executable, "-u", "-m", "tools.render_policy", "--task",
                       "DoubleFeet-LineFollow-v2", "--checkpoint", str(model), "--seconds", "30",
                       "--seed", "2201", "--format", "mp4", "--view", "whole",
                       "--output", str(output / (phase + "_replay"))]
            for override in [*OVERRIDES, "env.scene.robot.spawn.usd_path=" + str(usd)]:
                command.extend(["--override", override])
            run(phase + "_replay", command)
        unchanged = (
            sha(checkpoint) == CHECKPOINT_SHA256 and sha(usd) == metadata["payload_sha256"]
            and sha(metadata["source_usd"]) == metadata["source_sha256"]
            and all(sha(root / name) == value for name, value in hashes.items())
        )
        manifest.update(status="awaiting_review", completed_utc=datetime.now(UTC).isoformat(),
                        frozen_inputs_unchanged=unchanged,
                        all_final_numeric_pass=unchanged and all(r["passed"] == r["attempts"]
                                                               for r in after))
        save()
        print("PAYLOAD_EXPERIMENT_RESULT", json.dumps(manifest), flush=True)
        if not unchanged:
            raise RuntimeError("Frozen experiment inputs changed")
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
