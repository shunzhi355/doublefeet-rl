"""One reviewed payload refinement or frozen delivery audit; never auto-retrain.

The agent chooses each experiment after inspecting the previous failures. This
entry point fixes provenance, retains all first-episode failures, and uses the
unchanged acceptance functions. No hardware control or automatic promotion.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from tools.train_payload import passed_starts, sha, walk_overrides
from tools.validate_stability import OVERRIDES

POLICY_NOISE_BOUNDS = (("base_ang_vel", 0.05), ("projected_gravity", 0.02),
                       ("joint_pos", 0.005), ("joint_vel", 0.10))


def policy_noise_overrides(scale):
    """Actor-only additive noise; one preserves the original task configuration."""
    if isinstance(scale, bool) or not math.isfinite(scale) or not 1 <= scale <= 3:
        raise ValueError("Choose a finite actor noise scale in [1, 3]")
    if scale == 1:
        return []
    return [f"env.observations.policy.{term}.noise.n_{bound}={sign * amplitude * scale}"
            for term, amplitude in POLICY_NOISE_BOUNDS
            for bound, sign in (("min", -1), ("max", 1))]


def overrides(usd, yaw_weight, *, line=False, yaw=None, overflow_weight=100,
              far_consistency_gate=None, direction_filter=False):
    if not math.isfinite(yaw_weight) or not 0 < yaw_weight <= 4:
        raise ValueError("Choose a finite yaw penalty in (0, 4]")
    if not math.isfinite(overflow_weight) or not 0 < overflow_weight <= 500:
        raise ValueError("Choose a finite action overflow penalty in (0, 500]")
    if far_consistency_gate is not None and not 0 < far_consistency_gate <= 0.65:
        raise ValueError("Choose a far consistency gate in (0, 0.65]")
    if not isinstance(direction_filter, bool):
        raise ValueError("Direction filter must be a bool")
    original = ([*OVERRIDES, "env.scene.robot.spawn.usd_path=" + str(usd)]
                if line else walk_overrides(usd, yaw))
    result = []
    for item in original:
        if item.startswith("env.rewards.yaw_error.weight="):
            item = f"env.rewards.yaw_error.weight={-float(yaw_weight)}"
        elif item.startswith("env.rewards.action_overflow.weight="):
            item = f"env.rewards.action_overflow.weight={-overflow_weight:g}"
        result.append(item)
    if line and far_consistency_gate is not None:
        result.append("env.commands.base_velocity.tracker_far_consistency_gate="
                      + str(far_consistency_gate))
    if line and direction_filter:
        result.append("env.commands.base_velocity.tracker_direction_filter=True")
    return result


def training_overrides(usd, yaw_weight, *, overflow_weight=100, noise_scale=1):
    return [*overrides(usd, yaw_weight, overflow_weight=overflow_weight),
            *policy_noise_overrides(noise_scale)]


def evaluation_plan(usd, yaw_weight, seed_base, suite, *, overflow_weight=100,
                    extra_line_seeds=(), far_consistency_gate=None, direction_filter=False,
                    noise_regression_seeds=()):
    if seed_base < 2300 or seed_base % 100:
        raise ValueError("Reserve a new seed block (>=2300, divisible by 100)")
    if (len(set(extra_line_seeds)) != len(extra_line_seeds)
            or any(not isinstance(s, int) or s < 0 or s in (2011, 2112)
                   or seed_base <= s < seed_base + 100 for s in extra_line_seeds)
            or (extra_line_seeds and suite != "development")):
        raise ValueError("Extra regression seeds must be unique and outside the holdout block")
    if (len(set(noise_regression_seeds)) != len(noise_regression_seeds)
            or any(type(s) is not int or s < 0 or seed_base <= s < seed_base + 100
                   for s in noise_regression_seeds)
            or (noise_regression_seeds and suite != "development")):
        raise ValueError("Noise regression seeds must be unique and outside the holdout block")
    result = []

    def add(name, group, seed, seconds, n, *, line=True, yaw=None, extra=(), laps=1):
        result.append({
            "name": name, "group": group, "seed": seed, "seconds": seconds,
            "num_envs": n, "minimum_laps": laps if line else 0,
            "task": "DoubleFeet-LineFollow-v2" if line else "DoubleFeet-CommandWalk-v2",
            "overrides": [*overrides(usd, yaw_weight, line=line, yaw=yaw,
                                     overflow_weight=overflow_weight,
                                     far_consistency_gate=far_consistency_gate,
                                     direction_filter=direction_filter), *extra],
        })

    if suite == "development":
        for group, first in (("regression", 2001), ("holdout", seed_base + 1)):
            for i, yaw in enumerate((0.0, 0.08, -0.08)):
                add(f"{group}_walk_{first + i}", group, first + i, 30, 16,
                    line=False, yaw=yaw)
        for seed in (2011, 2112, *extra_line_seeds, seed_base + 11, seed_base + 12):
            group = "holdout" if seed in (seed_base + 11, seed_base + 12) else "regression"
            add(f"{group}_line_{seed}", group, seed, 150, 8)
        for seed in noise_regression_seeds:
            add(f"regression_noise2x_line_{seed}", "regression_noise2x", seed, 150, 8,
                extra=policy_noise_overrides(2))
    elif suite == "delivery":
        for seed in range(seed_base + 1, seed_base + 9):
            add(f"nominal_{seed}", "nominal", seed, 150, 8)
        add(f"long_{seed_base + 11}", "long", seed_base + 11, 600, 8, laps=4)
        stress = {
            "initial_offset": [
                'env.events.reset_base.params={"lateral_range":0.03,'
                '"yaw_range":0.16,"randomize":True}',
            ],
            "observation_noise2x": policy_noise_overrides(2),
        }
        for group, extra in stress.items():
            for seed in (seed_base + 1, seed_base + 2):
                add(f"{group}_{seed}", group, seed, 150, 8, extra=extra)
    else:
        raise ValueError("Unknown suite")
    return result


def assess(case, report, checkpoint):
    expected = {"task": case["task"], "checkpoint": str(checkpoint), "seed": case["seed"],
                "requested_seconds": case["seconds"], "num_envs": case["num_envs"],
                "observations_corruption": True, "policy_deterministic": True,
                "overrides": case["overrides"],
                "camera_trace_directory": case.get("camera_trace_directory")}
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Evaluation provenance mismatch: " + case["name"])
    # Also validates order, array lengths and first-episode durations.
    passed = passed_starts(case, report)
    line = "LineFollow" in case["task"]
    if line:
        laps = report.get("full_laps", [])
        if len(laps) != case["num_envs"] or not all(math.isfinite(x) for x in laps):
            raise ValueError("Invalid continuous lap count")
        for i, row in enumerate(report.get("per_environment", [])):
            complete = (not row["line_failures"] and not report["first_episode_failures"][i]
                        and report["first_episode_seconds"][i] >= case["seconds"] - 1e-3)
            if complete and laps[i] < case["minimum_laps"]:
                passed -= 1
    return {"name": case["name"], "group": case["group"], "attempts": case["num_envs"],
            "passed": passed, "survivors": report["survivors"],
            "mean_speed_m_s": report.get("mean_speed_m_s"),
            "speed_rmse_m_s": report.get("speed_rmse_m_s"),
            "yaw_rate_rmse_rad_s": report.get("yaw_rate_rmse_rad_s"),
            "cross_track_mean_m": report.get("cross_track_mean_m"),
            "cross_track_p95_m": report.get("cross_track_p95_m")}


def audit_configs(plan, usd):
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    audits = []
    for case in plan:
        cfg, _ = resolve_task_config(case["task"], "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *case["overrides"]])
        cfg.validate()
        assert Path(cfg.scene.robot.spawn.usd_path).resolve() == usd
        assert list(cfg.commands.gait.clearance_m) == [0.006, 0.006]
        assert list(cfg.commands.gait.frequency_hz) == [1.0, 1.0]
        assert cfg.actions.joint_pos.max_target_rate == 2.0
        assert cfg.actions.joint_pos.time_constant == 0.05
        if "LineFollow" in case["task"]:
            assert cfg.commands.base_velocity.steering_mode == "ground_pursuit"
            assert cfg.commands.base_velocity.pursuit_yaw_gain == 1.15
            assert cfg.commands.base_velocity.target_speed == 0.06
            assert cfg.commands.base_velocity.yaw_limit == 0.12
        if case["group"] == "initial_offset":
            assert cfg.events.reset_base.params == {
                "lateral_range": 0.03, "yaw_range": 0.16, "randomize": True,
            }
        audits.append({"case": case["name"], "usd": str(usd),
                       "yaw_weight": cfg.rewards.yaw_error.weight,
                       "overflow_weight": cfg.rewards.action_overflow.weight,
                       "far_consistency_gate": getattr(cfg.commands.base_velocity,
                                                       "tracker_far_consistency_gate", None),
                       "direction_filter": getattr(cfg.commands.base_velocity,
                                                   "tracker_direction_filter", False)})
    return audits


def audit_training_config(setup, usd, noise_scale):
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    cfg, _ = resolve_task_config("DoubleFeet-CommandWalk-v2", "rsl_rl_cfg_entry_point",
                                overrides=["physics=newton_mjwarp", *setup])
    cfg.validate()
    assert Path(cfg.scene.robot.spawn.usd_path).resolve() == usd
    assert cfg.observations.policy.enable_corruption
    assert not cfg.observations.critic.enable_corruption
    assert cfg.observations.policy.history_length == 5
    assert cfg.observations.policy.joint_vel.scale == 0.05
    bounds = {}
    for name, amplitude in POLICY_NOISE_BOUNDS:
        noise = getattr(cfg.observations.policy, name).noise
        assert noise.operation == "add"
        assert noise.n_min == -amplitude * noise_scale and noise.n_max == amplitude * noise_scale
        bounds[name] = [noise.n_min, noise.n_max]
    return {"usd": str(usd), "actor_noise_scale": noise_scale, "actor_noise_bounds": bounds,
            "actor_corruption": True, "critic_corruption": False, "history_length": 5,
            "joint_velocity_scale": 0.05}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--seed", type=int, default=69)
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--yaw-weight", type=float, default=2.0)
    parser.add_argument("--overflow-weight", type=float, default=100)
    parser.add_argument("--far-consistency-gate", type=float)
    parser.add_argument("--direction-filter", action="store_true")
    parser.add_argument("--extra-line-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--noise-regression-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--training-noise-scale", type=float, default=1)
    parser.add_argument("--camera-trace", action="store_true")
    parser.add_argument("--suite", choices=("development", "delivery"), default="development")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not 0 <= args.updates <= 1000 or (args.suite == "delivery" and args.updates):
        parser.error("Use a bounded 0..1000 update batch; delivery must have zero updates")
    if not args.updates and args.training_noise_scale != 1:
        parser.error("Nondefault training noise requires actual training updates")
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Invalid iteration name")
    root = Path(__file__).resolve().parents[1]
    output, checkpoint, usd = (p.resolve() for p in (args.output, args.checkpoint, args.usd))
    output.relative_to(root / "outputs")
    checkpoint.relative_to(root)
    usd.relative_to(root)
    iteration_dir = root / "outputs/iterations" / args.name
    if output.exists() or (args.updates and iteration_dir.exists()):
        parser.error("Refusing to overwrite an existing experiment")
    if sha(checkpoint) != args.checkpoint_sha256:
        raise ValueError("Input checkpoint SHA256 mismatch")
    metadata = json.loads(usd.with_suffix(".json").read_text())
    probe = json.loads(args.probe.read_text())
    if not (metadata["added_mass_kg"] == 1.0
            and probe["mass_inertia_verified"] and probe["zero_action_pass"]
            and probe["usd"] == str(usd)
            and probe["payload_sha256"] == metadata["payload_sha256"] == sha(usd)
            and sha(metadata["source_usd"]) == metadata["source_sha256"]):
        raise ValueError("Loaded asset or native preflight changed")
    plan = evaluation_plan(usd, args.yaw_weight, args.seed_base, args.suite,
                           overflow_weight=args.overflow_weight,
                           extra_line_seeds=args.extra_line_seeds,
                           far_consistency_gate=args.far_consistency_gate,
                           direction_filter=args.direction_filter,
                           noise_regression_seeds=args.noise_regression_seeds)
    train_setup = training_overrides(usd, args.yaw_weight, overflow_weight=args.overflow_weight,
                                     noise_scale=args.training_noise_scale)
    training_audit = (audit_training_config(train_setup, usd, args.training_noise_scale)
                      if args.updates else None)
    if args.camera_trace:
        for case in plan:
            if "LineFollow" in case["task"]:
                case["camera_trace_directory"] = str(output / (case["name"] + "_camera"))
    audits = audit_configs(plan, usd)
    output.mkdir(parents=True, exist_ok=False)
    paths = {root / n for n in ("pyproject.toml", "uv.lock",
             "src/doublefeet_rl/assets/data/doublefeet/model.json",
             "src/doublefeet_rl/assets/data/track/arena.usda")}
    for folder in ("src", "tools", "tests"):
        paths.update((root / folder).rglob("*.py"))
    hashes = {str(p.relative_to(root)): sha(p) for p in sorted(paths)}
    with zipfile.ZipFile(output / "source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(root))
    for source, name in ((usd, "payload.usd"), (usd.with_suffix(".json"), "payload.json"),
                         (args.probe, "runtime_probe.json"), (checkpoint, "model_input.pt")):
        shutil.copy2(source, output / name)
    manifest = {
        "name": args.name, "started_utc": datetime.now(UTC).isoformat(), "status": "prepared",
        "suite": args.suite, "updates": args.updates, "training_seed": args.seed,
        "training_num_envs": 256, "jobs": args.jobs, "seed_base": args.seed_base,
        "yaw_weight": args.yaw_weight, "overflow_weight": args.overflow_weight,
        "far_consistency_gate": args.far_consistency_gate,
        "direction_filter": args.direction_filter,
        "extra_line_seeds": args.extra_line_seeds, "camera_trace": args.camera_trace,
        "noise_regression_seeds": args.noise_regression_seeds,
        "training_actor_noise_scale": args.training_noise_scale if args.updates else None,
        "training_config_audit": training_audit,
        "input_checkpoint": str(checkpoint), "input_sha256": args.checkpoint_sha256,
        "training_overrides": train_setup, "payload": metadata,
        "cases": plan, "source_hashes": hashes, "config_audit": audits,
        "hardware_qualified": False, "automatically_promoted": False,
    }

    def save():
        temporary = output / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(output / "manifest.json")

    def run(name, command):
        print("START", name, flush=True)
        with (output / (name + ".log")).open("x", encoding="utf-8") as stream:
            subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print("FINISH", name, flush=True)

    def evaluate(case):
        report_file = output / (case["name"] + ".json")
        command = [sys.executable, "-u", "-m", "tools.evaluate_policy", "--task", case["task"],
                   "--checkpoint", str(candidate), "--seed", str(case["seed"]),
                   "--seconds", str(case["seconds"]), "--num-envs", str(case["num_envs"]),
                   "--observation-noise", "--output", str(report_file)]
        if case.get("camera_trace_directory"):
            command.extend(["--camera-trace-dir", case["camera_trace_directory"]])
        for override in case["overrides"]:
            command.extend(["--override", override])
        run(case["name"], command)
        return assess(case, json.loads(report_file.read_text()), candidate)

    try:
        save()
        candidate = checkpoint
        if args.updates:
            manifest["status"] = "training"
            save()
            command = [sys.executable, "-u", "-m", "tools.train_iteration", "--task",
                       "DoubleFeet-CommandWalk-v2", "--iterations", str(args.updates),
                       "--num-envs", "256", "--seed", str(args.seed), "--name", args.name,
                       "--checkpoint", str(checkpoint), "--eval-seconds", "30"]
            for override in manifest["training_overrides"]:
                command.extend(["--override", override])
            run("training", command)
            trained = json.loads((iteration_dir / "manifest.json").read_text())
            candidate = Path(trained["checkpoint"])
        shutil.copy2(candidate, output / "model_candidate.pt")
        manifest.update(status="evaluation", candidate_checkpoint=str(candidate),
                        candidate_sha256=sha(candidate))
        save()
        results = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for result in pool.map(evaluate, plan):
                results.append(result)
                manifest["results"] = results
                save()
                print("CASE_RESULT", json.dumps(result), flush=True)
        manifest["status"] = "replay"
        save()
        command = [sys.executable, "-u", "-m", "tools.render_policy", "--task",
                   "DoubleFeet-LineFollow-v2", "--checkpoint", str(candidate), "--seconds",
                   "150" if args.suite == "delivery" else "30", "--seed",
                   str(args.seed_base + 21), "--format", "mp4", "--view", "whole",
                   "--output", str(output / "replay")]
        for override in overrides(usd, args.yaw_weight, line=True,
                                   overflow_weight=args.overflow_weight,
                                   far_consistency_gate=args.far_consistency_gate,
                                   direction_filter=args.direction_filter):
            command.extend(["--override", override])
        run("replay", command)
        unchanged = (sha(checkpoint) == args.checkpoint_sha256
                     and sha(candidate) == manifest["candidate_sha256"]
                     and sha(usd) == metadata["payload_sha256"]
                     and sha(metadata["source_usd"]) == metadata["source_sha256"]
                     and all(sha(root / name) == digest for name, digest in hashes.items()))
        manifest.update(status="awaiting_review", completed_utc=datetime.now(UTC).isoformat(),
                        frozen_inputs_unchanged=unchanged,
                        all_final_numeric_pass=unchanged and all(r["passed"] == r["attempts"]
                                                               for r in results))
        save()
        print("REFINEMENT_RESULT", manifest["all_final_numeric_pass"], flush=True)
        if not unchanged:
            raise RuntimeError("Frozen experiment inputs changed")
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
