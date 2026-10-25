"""Frozen iteration21 stability audit. No training or controller modifications.

Each case runs the existing first-episode evaluator in a separate process. Failure
is recorded, never retried or averaged away. Output folders cannot be overwritten.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

CHECKPOINT = (
    "logs/rsl_rl/doublefeet_smooth/"
    "2026-10-24_19-12-58_iter21_headroom_weight_20261024_191253/model_7692.pt"
)
CHECKPOINT_SHA256 = "43f488813d7ae5aa224dcb95e8208e3ead2c6764f55a8a8de2f5251acb2beffa"
TASK = "DoubleFeet-LineFollow-v2"
FRICTION_ARENA = (
    Path(__file__).resolve().parents[1]
    / "outputs/stability_inputs_20261025/arena_mu0p6.usda"
)
OVERRIDES = [
    "env.rewards.track_ang_vel.params.std=0.08",
    "env.rewards.action_overflow.weight=-100",
    "env.rewards.action_overflow.params.margin=0.8",
    "env.rewards.yaw_error.weight=-1.0",
    "env.commands.gait.frequency_hz=[1.0,1.0]",
    "env.rewards.forward_error.weight=-1.0",
    "agent.actor.distribution_cfg.std_range=[0.04,0.2]",
    "env.commands.base_velocity.yaw_limit=0.12",
    "env.commands.base_velocity.steering_mode=ground_pursuit",
    "env.commands.base_velocity.tracker_max_jump=0.2",
    "env.commands.base_velocity.pursuit_use_raw_far=True",
    "env.commands.base_velocity.pursuit_yaw_gain=1.15",
]


def cases():
    result = [
        {"name": f"nominal_{seed}", "group": "nominal", "seed": seed,
         "seconds": 150, "num_envs": 8, "minimum_laps": 1, "extra_overrides": []}
        for seed in range(1901, 1909)
    ]
    result.append({"name": "long_1911", "group": "long", "seed": 1911,
                   "seconds": 600, "num_envs": 8, "minimum_laps": 4,
                   "extra_overrides": []})
    stress = {
        "initial_offset": [
            'env.events.reset_base.params={"lateral_range":0.03,"yaw_range":0.16,"randomize":True}',
        ],
        "observation_noise2x": [
            f"env.observations.policy.{term}.noise.n_{bound}={sign * amplitude}"
            for term, amplitude in (("base_ang_vel", 0.10), ("projected_gravity", 0.04),
                                    ("joint_pos", 0.010), ("joint_vel", 0.20))
            for bound, sign in (("min", -1), ("max", 1))
        ],
        "lower_robot_friction": [
            "env.events.physics_material.params.static_friction_range=[0.6,0.6]",
            # Newton uses one mu; dynamic_friction_range is ignored. Lower the
            # floor too: MuJoCo takes max(mu1, mu2) at equal contact priority.
            "env.scene.track.spawn.usd_path=" + str(FRICTION_ARENA),
        ],
    }
    for group, overrides in stress.items():
        for seed in (1901, 1902):
            result.append({"name": f"{group}_{seed}", "group": group, "seed": seed,
                           "seconds": 150, "num_envs": 8, "minimum_laps": 1,
                           "extra_overrides": overrides})
    return result


def command(case, output, executable=sys.executable):
    result = [executable, "-u", "-m", "tools.evaluate_policy", "--task", TASK,
              "--checkpoint", CHECKPOINT, "--num-envs", str(case["num_envs"]),
              "--seconds", str(case["seconds"]), "--seed", str(case["seed"]),
              "--observation-noise", "--output", str(output)]
    for override in [*OVERRIDES, *case["extra_overrides"]]:
        result.extend(["--override", override])
    return result


def assess(case, report):
    """Additional long-duration gate; never weaken the original per-start gates."""
    expected = {
        "task": TASK, "checkpoint": CHECKPOINT, "seed": case["seed"],
        "num_envs": case["num_envs"], "requested_seconds": case["seconds"],
        "observations_corruption": True, "policy_deterministic": True,
        "overrides": [*OVERRIDES, *case["extra_overrides"]],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Report provenance mismatch: {case['name']} {key}")
    n = case["num_envs"]
    for key in ("first_episode_seconds", "first_episode_failures", "full_laps",
                "per_environment"):
        if len(report.get(key, [])) != n:
            raise ValueError(f"Incomplete report: {case['name']} {key}")
    failures = []
    for i, metric in enumerate(report["per_environment"]):
        if metric["index"] != i:
            raise ValueError("Unexpected environment order")
        reasons = list(metric["line_failures"])
        duration = report["first_episode_seconds"][i]
        laps = report["full_laps"][i]
        if not isinstance(duration, (int, float)) or not math.isfinite(duration):
            raise ValueError("Invalid survival duration")
        if not isinstance(laps, (int, float)) or not math.isfinite(laps):
            raise ValueError("Invalid continuous lap count")
        if (duration < case["seconds"] - 1e-3
                or report["first_episode_failures"][i]):
            reasons.append("did_not_survive_requested_duration")
        if laps < case["minimum_laps"]:
            reasons.append("insufficient_continuous_laps")
        if reasons:
            failures.append({"env": i, "reasons": reasons,
                             "seconds": report["first_episode_seconds"][i],
                             "termination": report["first_episode_failures"][i],
                             "full_laps": report["full_laps"][i]})
    return {"name": case["name"], "group": case["group"], "seed": case["seed"],
            "attempts": n, "passed": n - len(failures), "failures": failures,
            "all_pass": not failures and report["numeric_gate_pass"],
            "mean_speed_m_s": report.get("mean_speed_m_s"),
            "cross_track_mean_m": report.get("cross_track_mean_m"),
            "cross_track_p95_m": report.get("cross_track_p95_m"),
            "body_roll_p95_deg": report.get("body_roll_p95_deg"),
            "raw_clip_fraction": report.get("raw_clip_fraction"),
            "minimum_observed_laps": min(report["full_laps"])}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_friction_fixture(root):
    """Generate an isolated USD variant; never edit the normal arena."""
    from pxr import Sdf, Usd

    source = root / "src/doublefeet_rl/assets/data/track/arena.usda"
    source_hash = digest(source)
    layer = Sdf.Layer.CreateAnonymous("arena_mu0p6.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
    stage = Usd.Stage.Open(layer)
    material = stage.GetPrimAtPath("/Track/Materials/Floor")
    assert material.IsValid()
    for name in ("physics:staticFriction", "physics:dynamicFriction"):
        attribute = material.GetAttribute(name)
        assert attribute.Get() == 1.0
        attribute.Set(0.6)
    expected = layer.ExportToString()
    if FRICTION_ARENA.exists():
        if Sdf.Layer.FindOrOpen(str(FRICTION_ARENA)).ExportToString() != expected:
            raise ValueError("Existing friction fixture differs; refusing overwrite")
    else:
        FRICTION_ARENA.parent.mkdir(parents=True, exist_ok=True)
        layer.Export(str(FRICTION_ARENA))
    assert digest(source) == source_hash
    return {"base_arena_sha256": source_hash,
            "friction_arena": str(FRICTION_ARENA),
            "friction_arena_sha256": digest(FRICTION_ARENA)}


def audit_configs(selected):
    """Native config resolution before running any physics, including copy checks."""
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    audits = {}
    for case in selected:
        if case["group"] in audits:
            continue
        cfg, _ = resolve_task_config(
            TASK, "rsl_rl_cfg_entry_point",
            overrides=["physics=newton_mjwarp", *OVERRIDES, *case["extra_overrides"]],
        )
        cfg = cfg.copy()
        cfg.validate()
        assert list(cfg.commands.gait.clearance_m) == [0.006, 0.006]
        assert list(cfg.commands.gait.frequency_hz) == [1.0, 1.0]
        assert cfg.actions.joint_pos.max_target_rate == 2.0
        assert cfg.actions.joint_pos.time_constant == 0.05
        assert cfg.commands.base_velocity.steering_mode == "ground_pursuit"
        assert cfg.commands.base_velocity.pursuit_yaw_gain == 1.15
        assert isinstance(cfg.events.reset_base.params, dict), "Reset parameters must be a dict"
        if case["group"] == "initial_offset":
            assert cfg.events.reset_base.params == {
                "lateral_range": 0.03, "yaw_range": 0.16, "randomize": True,
            }
        material = cfg.events.physics_material.params
        audits[case["group"]] = {
            "reset_parameters": cfg.events.reset_base.params,
            "robot_static_friction": material["static_friction_range"],
            "robot_dynamic_friction": material["dynamic_friction_range"],
            "track_usd": str(cfg.scene.track.spawn.usd_path),
            "policy_noise_ranges": {
                name: [getattr(cfg.observations.policy, name).noise.n_min,
                       getattr(cfg.observations.policy, name).noise.n_max]
                for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
            },
            "gait_clearance_m": list(cfg.commands.gait.clearance_m),
            "gait_frequency_hz": list(cfg.commands.gait.frequency_hz),
        }
    return audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--groups", nargs="+", choices=sorted({c["group"] for c in cases()}))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    selected = [c for c in cases() if args.groups is None or c["group"] in args.groups]
    if digest(root / CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("Frozen checkpoint SHA256 mismatch")
    if args.output.exists():
        parser.error("Refusing to overwrite a stability audit")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = (prepare_friction_fixture(root)
               if any(c["group"] == "lower_robot_friction" for c in selected) else None)
    audits = audit_configs(selected)
    (output / "config_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    paths = {root / "pyproject.toml", root / "uv.lock"}
    for folder in ("src", "tools", "tests"):
        paths.update((root / folder).rglob("*.py"))
    paths.add(root / "src/doublefeet_rl/assets/data/doublefeet/model.json")
    paths.add(root / "src/doublefeet_rl/assets/data/track/arena.usda")
    if fixture:
        paths.add(FRICTION_ARENA)
    hashes = {str(p.relative_to(root)): digest(p) for p in sorted(paths)}
    with zipfile.ZipFile(output / "source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(root))
    manifest = {
        "started_utc": datetime.now(UTC).isoformat(), "checkpoint": CHECKPOINT,
        "checkpoint_sha256": CHECKPOINT_SHA256, "task": TASK, "cases": selected,
        "source_hashes": hashes, "jobs": args.jobs, "audit_only": args.audit_only,
        "friction_fixture": fixture,
        "user_gait_feedback": "2026-10-25: gait acceptable; prioritize stability validation",
        "scope": "Frozen simulation validation only; no training or hardware control",
        "limits": ["Stress cases reuse two nominal seeds for comparison; not independent trials.",
                   "Actor noise is not visual AHRS drift/delay or camera corruption.",
                   "Newton uses one mu; friction group sets robot and isolated floor copy to 0.6.",
                   "No force impulses, uneven terrain, mass or camera calibration perturbations."],
        "commands": {c["name"]: command(c, output / (c["name"] + ".json")) for c in selected},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.audit_only:
        print("CONFIG_AUDIT_PASS", json.dumps(audits), flush=True)
        return

    def run(case):
        started = time.monotonic()
        name = case["name"]
        print("START", name, flush=True)
        with (output / (name + ".log")).open("x", encoding="utf-8") as log:
            process = subprocess.run(manifest["commands"][name], cwd=root,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        result = {"name": name, "group": case["group"], "exit_code": process.returncode,
                  "wall_seconds": round(time.monotonic() - started, 2)}
        try:
            if process.returncode != 0:
                raise RuntimeError(f"Evaluator exited {process.returncode}")
            report = json.loads((output / (name + ".json")).read_text(encoding="utf-8"))
            result.update(assess(case, report))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            result.update(all_pass=False, error=str(exc))
        (output / (name + ".status.json")).write_text(json.dumps(result, indent=2),
                                                       encoding="utf-8")
        print("FINISH", json.dumps(result), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(run, selected))
    unchanged = (digest(root / CHECKPOINT) == CHECKPOINT_SHA256
                 and all(digest(root / name) == value for name, value in hashes.items()))
    summary = {"completed_utc": datetime.now(UTC).isoformat(),
               "all_requested_cases_pass": unchanged and all(r["all_pass"] for r in results),
               "checkpoint_and_source_unchanged": unchanged, "results": results,
               "hardware_qualified": False}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("STABILITY_SUMMARY", json.dumps(summary), flush=True)
    if not summary["all_requested_cases_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
