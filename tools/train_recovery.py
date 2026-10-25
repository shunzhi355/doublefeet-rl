"""One bounded, isolated recovery-learning attempt; no automatic promotion or retraining."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.train_payload import sha
from tools.train_robustness import freeze_source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--profile", choices=("initial", "holding"), default="initial")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    args = p.parse_args()
    if (
        not args.name.replace("_", "").replace("-", "").isalnum()
        or not 1 <= args.iterations <= 1000
    ):
        p.error("Use unique safe name and at most 1000 updates")
    if bool(args.checkpoint) != bool(args.checkpoint_sha256):
        p.error("Both resume checkpoint and SHA256 are required")
    if args.profile == "holding" and not args.checkpoint:
        p.error("Holding refinement requires the reviewed recovery parent")
    if args.checkpoint and sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Recovery parent checksum mismatch")
    task = (
        "DoubleFeet-SettledRecovery-v0"
        if args.profile == "initial"
        else "DoubleFeet-SettledRecovery-v1"
    )
    training_seed = 3401 if args.profile == "initial" else 3402
    root = Path(__file__).resolve().parents[1]
    poses = root / "outputs/robust_inputs/recovery_states_v1.json"
    probe = json.loads(args.probe.read_text())
    if (
        not probe["initialization_qualified"]
        or not probe["physics_finite"]
        or probe["settled_poses_sha256"] != sha(poses)
        or probe["task"] != task
    ):
        raise ValueError("Physically settled native initialization preflight is required")
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    shutil.copy2(args.probe, output / "initialization_probe.json")
    poses = frozen / "outputs/robust_inputs/recovery_states_v1.json"
    resume = None
    if args.checkpoint:
        resume = frozen / "outputs/robust_inputs/recovery_resume.pt"
        shutil.copy2(args.checkpoint, resume)
    overrides = [
        "env.events.reset_base.params.pose_file=" + str(poses),
        "env.events.reset_base.params.pose_sha256=" + sha(poses),
        "env.events.reset_base.params.standing_probability="
        + ("0.25" if args.profile == "initial" else "0.5"),
    ]
    manifest = {
        "status": "training",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_hashes": hashes,
        "started_utc": datetime.now(UTC).isoformat(),
        "training_seed": training_seed,
        "task": task,
        "profile": args.profile,
        "parent_sha256": args.checkpoint_sha256,
        "iterations": args.iterations,
        "initialization_probe_sha256": sha(args.probe),
        "poses_sha256": sha(poses),
        "training_overrides": overrides,
        "results": [],
        "recovery_qualified": False,
        "hardware_qualified": False,
        "action_contract": "Recovery-only full95percentURDF; NOT walking-checkpoint compatible",
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def run(name, command):
        manifest["current_job"], manifest["current_command"] = name, command
        save()
        with (output / (name + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=frozen,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    try:
        command = [
            sys.executable,
            "-u",
            "-m",
            "isaaclab",
            "train",
            "--task",
            task,
            "--rl_library",
            "rsl_rl",
            "--num_envs",
            "256",
            "--max_iterations",
            str(args.iterations),
            "--seed",
            str(training_seed),
            "--experiment_name",
            "doublefeet_recovery",
            "--run_name",
            args.name,
            "--viz",
            "none",
            "physics=newton_mjwarp",
            *overrides,
        ]
        if resume:
            command += ["--checkpoint", str(resume)]
        run("train", command)
        runs = list((frozen / "logs/rsl_rl/doublefeet_recovery").glob("*" + args.name))
        if len(runs) != 1:
            raise ValueError("Expected exactly one fresh recovery run")
        model = max(runs[0].glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
        manifest.update(candidate=str(model), candidate_sha256=sha(model), status="evaluating")
        for seed in (3421, 3422):
            name = f"fallen_{seed}"
            report = output / (name + ".json")
            run(
                name,
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.evaluate_recovery",
                    "--task",
                    task,
                    "--checkpoint",
                    str(model),
                    "--checkpoint-sha256",
                    sha(model),
                    "--poses",
                    str(poses),
                    "--poses-sha256",
                    sha(poses),
                    "--output",
                    str(report),
                    "--seed",
                    str(seed),
                ],
            )
            data = json.loads(report.read_text())
            manifest["results"].append(
                {
                    "name": name,
                    "standing_dwell_passed": data["standing_dwell_passed"],
                    "attempts": len(data["starts"]),
                    "sha256": sha(report),
                }
            )
            save()
        assert all(sha(frozen / n) == digest for n, digest in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
