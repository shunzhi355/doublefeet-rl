"""One bounded training batch followed by independent evaluation.

Does NOT automatically retrain after a failed evaluation: inspect the report and
choose the next experiment. Runs safely inside tmux; no hardware control exists.
"""

import argparse
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="DoubleFeet-SmoothWalk-v1")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--eval-seconds", type=float, default=30)
    parser.add_argument("--eval-num-envs", type=int, choices=(16, 512), default=16,
                        help="Auxiliary training-domain smoke size, not formal acceptance")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("Iterations/environment count must be positive")
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Name must contain only letters, digits, '-' or '_'")
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs" / "iterations" / args.name
    out.mkdir(parents=True, exist_ok=False)
    run = args.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = vars(args) | {"run_name": run, "status": "validating"}

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in ("src", "tools", "tests"):
            for path in (root / folder).rglob("*.py"):
                archive.write(path, path.relative_to(root))
        for name in (
            "pyproject.toml",
            "uv.lock",
            "docs/TRAINING_ITERATIONS.md",
            "src/doublefeet_rl/assets/data/doublefeet/model.json",
        ):
            archive.write(root / name, name)
    try:
        subprocess.run([sys.executable, "-m", "tools.check_usd"], cwd=root, check=True)
        command = [
            sys.executable,
            "-u",
            "-m",
            "isaaclab",
            "train",
            "--task",
            args.task,
            "--rl_library",
            "rsl_rl",
            "--num_envs",
            str(args.num_envs),
            "--max_iterations",
            str(args.iterations),
            "--seed",
            str(args.seed),
            "--experiment_name",
            "doublefeet_smooth",
            "--run_name",
            run,
            "--viz",
            "none",
            "physics=newton_mjwarp",
            *args.override,
        ]
        if args.checkpoint:
            command.extend(["--checkpoint", args.checkpoint])
        manifest.update(status="training", command=command)
        save()
        subprocess.run(command, cwd=root, check=True)
        runs = list((root / "logs/rsl_rl/doublefeet_smooth").glob("*" + run))
        if len(runs) != 1:
            raise RuntimeError(f"Expected one run, got {runs}")
        checkpoints = list(runs[0].glob("model_*.pt"))
        checkpoint = max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))
        manifest.update(status="evaluating", checkpoint=str(checkpoint))
        save()
        evaluate = [
            sys.executable,
            "-u",
            "-m",
            "tools.evaluate_policy",
            "--task",
            args.task,
            "--checkpoint",
            str(checkpoint),
            "--seconds",
            str(args.eval_seconds),
            "--num-envs",
            str(args.eval_num_envs),
            "--seed",
            str(args.seed + 100),
            "--output",
            str(out / "evaluation.json"),
        ]
        for override in args.override:
            if override.startswith("env."):
                evaluate.extend(["--override", override])
        subprocess.run(evaluate, cwd=root, check=True)
        result = json.loads((out / "evaluation.json").read_text())
        manifest.update(
            status="awaiting_analysis",
            stage_pass=result.get("stage_pass", False),
            numeric_gate_pass=result.get("numeric_gate_pass", False),
            accepted=result["accepted"],
        )
        save()
        print("ITERATION_RESULT", json.dumps(manifest), flush=True)
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
