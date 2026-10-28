"""Single-factor development diagnostics, not held-out delivery or automatic promotion."""

import argparse
import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source, observation_task


def diagnostic_plan(usd):
    neutral = [
        "env.events.physics_material.params.static_friction_range=[1.0,1.0]",
        "env.events.payload_mass.params.mass_distribution_params=[0.0,0.0]",
        *[
            f"env.events.servo_variation.params.{name}=[1.0,1.0]"
            for name in ("kp_range", "kd_range", "strength_range", "speed_range")
        ],
        "env.events.push_robot.params.x=0.0",
        "env.events.push_robot.params.y=0.0",
        "env.actions.joint_pos.delay_steps=[0,0]",
        *[
            f"env.observations.policy.{name}.params.delay_steps=[0,0]"
            for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
        ],
    ]
    variations = {
        "nominalized": [],
        "friction_low": ["env.events.physics_material.params.static_friction_range=[0.65,0.65]"],
        "friction_high": ["env.events.physics_material.params.static_friction_range=[1.1,1.1]"],
        "mass_low": ["env.events.payload_mass.params.mass_distribution_params=[-0.1,-0.1]"],
        "mass_high": ["env.events.payload_mass.params.mass_distribution_params=[0.1,0.1]"],
        "servo_gains": [
            f"env.events.servo_variation.params.{name}=[0.9,1.1]"
            for name in ("kp_range", "kd_range")
        ],
        "servo_strength_speed": [
            f"env.events.servo_variation.params.{name}=[0.85,0.85]"
            for name in ("strength_range", "speed_range")
        ],
        "action_lag_20ms": ["env.actions.joint_pos.delay_steps=[1,1]"],
        "sensor_lag_20ms": [
            f"env.observations.policy.{name}.params.delay_steps=[1,1]"
            for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
        ],
        "push_xy": ["env.events.push_robot.params.x=0.03", "env.events.push_robot.params.y=0.02"],
        "actor_noise2x": policy_noise_overrides(2),
    }
    result = []
    for name, extra in variations.items():
        # Resolve duplicate assignments explicitly, retaining exact effective provenance.
        settings = {}
        for item in [*overrides(usd, 2.5, yaw=0.0, overflow_weight=200), *neutral, *extra]:
            key, value = item.split("=", 1)
            settings[key] = value
        result.append(
            {
                "name": name,
                "task": "DoubleFeet-RobustWalk-v3",
                "seed": 3331,
                "seconds": 30,
                "num_envs": 16,
                "overrides": [k + "=" + v for k, v in settings.items()],
            }
        )
    return result


def turning_plan(usd):
    """Additional development commands, never part of the reserved holdout block."""
    return [
        {
            "name": name,
            "task": "DoubleFeet-CommandWalk-v2",
            "seed": seed,
            "seconds": 30,
            "num_envs": 16,
            "overrides": overrides(usd, 2.5, yaw=yaw, overflow_weight=200),
        }
        for name, seed, yaw in (("yaw_positive", 3349, 0.08), ("yaw_negative", 3350, -0.08))
    ]


def interaction_plan(usd):
    """Fixed2x2x2 development contrast, with2x actor noise in all eight cases.

    All four measurement delays are coupled deliberately here, unlike the mixed
    task's independently sampled delays. This is not an exact failed-start replay
    or an independent qualification, and does not introduce new physical ranges.
    """
    neutral = diagnostic_plan(usd)[0]["overrides"]
    result = []
    for friction, delay, varied in product((1.0, 0.65), (0, 1), (False, True)):
        changes = [
            f"env.events.physics_material.params.static_friction_range=[{friction},{friction}]",
            f"env.actions.joint_pos.delay_steps=[{delay},{delay}]",
            *[
                f"env.observations.policy.{name}.params.delay_steps=[{delay},{delay}]"
                for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
            ],
            *policy_noise_overrides(2),
        ]
        if varied:
            changes += [
                f"env.events.servo_variation.params.{name}={bounds}"
                for name, bounds in (
                    ("kp_range", "[0.9,1.1]"),
                    ("kd_range", "[0.9,1.1]"),
                    ("strength_range", "[0.85,1.0]"),
                    ("speed_range", "[0.85,1.0]"),
                )
            ]
        values = dict(item.split("=", 1) for item in [*neutral, *changes])
        result.append(
            {
                "name": f"mu{str(friction).replace('.', 'p')}_lag{delay}_servo{int(varied)}",
                "task": "DoubleFeet-RobustWalk-v3",
                "seed": 3361,
                "seconds": 30,
                "num_envs": 16,
                "overrides": [key + "=" + value for key, value in values.items()],
            }
        )
    return result


def feedback_delay_plan(usd):
    """Four q/qd delay contrasts; action/IMU lag1, lowmu and varied servos fixed.

    New development seed3371, not an exact mixed-env4 replay or holdout. Repeat
    the same four cases for each preselected parent/candidate before interpreting.
    """
    base = next(c for c in interaction_plan(usd) if c["name"] == "mu0p65_lag1_servo1")
    result = []
    for q, qd in product((0, 1), repeat=2):
        settings = dict(item.split("=", 1) for item in base["overrides"])
        settings["env.observations.policy.joint_pos.params.delay_steps"] = f"[{q},{q}]"
        settings["env.observations.policy.joint_vel.params.delay_steps"] = f"[{qd},{qd}]"
        result.append(
            base
            | {
                "name": f"feedback_q{q}_qd{qd}",
                "seed": 3371,
                "overrides": [key + "=" + value for key, value in settings.items()],
            }
        )
    return result


def evaluation_command(python, case, checkpoint, report):
    """Use recorded case fields, not hard-coded defaults for a different plan."""
    command = [
        python,
        "-u",
        "-m",
        "tools.evaluate_policy",
        "--task",
        case["task"],
        "--checkpoint",
        str(checkpoint),
        "--seconds",
        str(case["seconds"]),
        "--num-envs",
        str(case["num_envs"]),
        "--seed",
        str(case["seed"]),
        "--observation-noise",
        "--output",
        str(report),
    ]
    for item in case["overrides"]:
        command += ["--override", item]
    return command


def exposed_mixed_line_plan(usd):
    """All8 previously exposed3500-block mixed150s cases, now development only."""
    from tools.qualify_robustness import holdout_plan

    return [case for case in holdout_plan(usd) if case["name"].startswith("mixed_line_")]


def validate_report(case, report, checkpoint):
    expected = {
        "task": case["task"],
        "checkpoint": str(checkpoint),
        "seed": case["seed"],
        "requested_seconds": case["seconds"],
        "num_envs": case["num_envs"],
        "overrides": case["overrides"],
        "observations_corruption": True,
        "policy_deterministic": True,
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Diagnostic report does not match its recorded case")


def validate_finite_payload(review, checkpoint_sha, payload_sha):
    """Require completed raw-score review before extending diagnostics to a new asset."""
    if (
        review.get("status") != "terminal600_updates_and_all192_development_starts_recomputed"
        or review.get("attempts") != 192
        or not review.get("all208_raw_metric_records_recomputed")
        or not review.get("original_gate_decisions_exact")
        or review.get("candidate_sha256") != checkpoint_sha
        or review.get("payload_sha256") != payload_sha
        or review.get("accepted") is not False
        or review.get("hardware_qualified") is not False
    ):
        raise ValueError("Require exact completed finite-payload candidate/asset review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Explicit270-input v5 family; physical factor plan is unchanged",
    )
    parser.add_argument(
        "--turning-checks",
        action="store_true",
        help="Append two fixed nominal +/-0.08rad/s development checks",
    )
    parser.add_argument(
        "--interactions-only",
        action="store_true",
        help="Use fixed8-case friction/delay/servo contrasts, all noise2x",
    )
    parser.add_argument(
        "--feedback-delays-only",
        action="store_true",
        help="Four q/qd delay contrasts at lowmu with action/IMUlag1, seed3371",
    )
    parser.add_argument(
        "--exposed-mixed-lines-only",
        action="store_true",
        help="All8 EXPOSED3500 mixed150s cases; development, never independent",
    )
    parser.add_argument("--payload", type=Path)
    parser.add_argument("--payload-sha256")
    parser.add_argument("--finite-payload-review", type=Path)
    parser.add_argument("--finite-payload-review-sha256")
    args = parser.parse_args()
    if (
        sum(
            (
                args.turning_checks,
                args.interactions_only,
                args.feedback_delays_only,
                args.exposed_mixed_lines_only,
            )
        )
        > 1
    ):
        parser.error("Factor/turn, interaction and feedback-delay suites are separate runs")
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Unique safe experiment name required")
    checkpoint = args.checkpoint.resolve()
    if sha(checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint hash mismatch")
    finite = None
    if any(
        (
            args.payload,
            args.payload_sha256,
            args.finite_payload_review,
            args.finite_payload_review_sha256,
        )
    ):
        if not all(
            (
                args.memory,
                args.payload,
                args.payload_sha256,
                args.finite_payload_review,
                args.finite_payload_review_sha256,
            )
        ):
            parser.error(
                "Finite payload requires explicit270-input memory and all asset/review hashes"
            )
        assert sha(args.payload) == args.payload_sha256
        assert sha(args.finite_payload_review) == args.finite_payload_review_sha256
        finite = json.loads(args.finite_payload_review.read_text())
        validate_finite_payload(finite, args.checkpoint_sha256, args.payload_sha256)
    root = Path(__file__).resolve().parents[1]
    exposed_claim_sha = None
    if args.exposed_mixed_lines_only:
        exposed_claim_sha = sha(root / "outputs/robust_holdout_3500_claim.json")
        if exposed_claim_sha != "84f1647172ca5b4f63c81170d8b5d57c309454107c615f67a593f42b4ee7bc20":
            raise ValueError("Require the actual permanently exposed round50 seed claim")
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    original_checkpoint = checkpoint
    checkpoint = frozen / "outputs/robust_inputs/diagnostic_candidate.pt"
    shutil.copy2(original_checkpoint, checkpoint)
    assert sha(checkpoint) == args.checkpoint_sha256
    make_plan = (
        exposed_mixed_line_plan
        if args.exposed_mixed_lines_only
        else feedback_delay_plan
        if args.feedback_delays_only
        else interaction_plan
        if args.interactions_only
        else diagnostic_plan
    )
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    if finite is not None:
        usd = frozen / "outputs/robust_inputs/diagnostic_finite_payload.usd"
        assert not usd.exists()
        shutil.copy2(args.payload, usd)
        assert sha(usd) == args.payload_sha256
        shutil.copy2(args.finite_payload_review, output / "finite_payload_review.json")
    plan = make_plan(usd)
    if args.turning_checks:
        plan += turning_plan(usd)
    for case in plan:
        case["task"] = observation_task(case["task"], memory=args.memory)
    manifest = {
        "status": "evaluating",
        "checkpoint": str(checkpoint),
        "original_checkpoint": str(original_checkpoint),
        "candidate": str(checkpoint),
        "candidate_sha256": args.checkpoint_sha256,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "checkpoint_sha256": args.checkpoint_sha256,
        "cases": plan,
        "observation_contract": "v5_requested_action_memory_270"
        if args.memory
        else "v2_scaled_220",
        "source_hashes": hashes,
        "results": [],
        "hardware_qualified": False,
        "turning_checks": args.turning_checks,
        "interactions_only": args.interactions_only,
        "feedback_delays_only": args.feedback_delays_only,
        "exposed_mixed_lines_only": args.exposed_mixed_lines_only,
        "exposed_block_claim_sha256": exposed_claim_sha,
        "scope": (
            "All8 EXPOSED3500-block mixed-line150s cases,64starts. Original noise2x, "
            "physics, delays,2mm startup and full-lap gates unchanged. Development "
            "regression only: permanently NOT independent for this or later candidates. "
            "No new seed claim or training between cases."
            if args.exposed_mixed_lines_only
            else "Four fixed q/qd0/20ms feedback contrasts, seed3371, all actornoise2x. "
            "Action/gyro/gravitylag1, mu.65, servoranges unchanged, nominalmass and "
            "zeroimpulses. FocusOFF. Compare actualdomain within/across selected models; "
            "Not an exact mixed-failure replay or independent qualification. "
            "No3500block use."
            if args.feedback_delays_only
            else "Fixed2x2x2 development contrast, pairedseed3361, all actornoise2x. "
            "Friction1/.65, delays0/20ms, servo nominal/random within existingbounds. "
            "All four sensor delays coupled; mass nominal, impulses zero. Not an exact "
            "mixed-failure replay or independent qualification. No3500block use."
            if args.interactions_only
            else "Development ablation; factor seed3331 is deliberate pairing, "
            "not independence. Optional turning seeds3349/3350 are development "
            "checks, not reserved3500-block qualification."
        ),
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if finite is not None:
        manifest.update(
            payload_sha256=args.payload_sha256,
            finite_payload_review_sha256=args.finite_payload_review_sha256,
            payload_scope="Explicit estimated finite payload; same development cases/gates, "
            "not hardware calibration or independent qualification.",
        )

    save()
    try:
        for case in plan:
            manifest["current_job"] = case["name"]
            save()
            report = output / (case["name"] + ".json")
            command = evaluation_command(sys.executable, case, checkpoint, report)
            motion = output / (case["name"] + "_motion.npz")
            if finite is not None:
                command += ["--initial-state-audit", "--motion-trace", str(motion)]
            with report.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            data = json.loads(report.read_text())
            validate_report(case, data, checkpoint)
            result = {
                "name": case["name"],
                "passed": passed_starts(case, data),
                "attempts": case["num_envs"],
                "report_sha256": sha(report),
            }
            if finite is not None:
                result.update(motion_sha256=sha(motion), survivors=data["survivors"])
            manifest["results"].append(result)
            save()
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
