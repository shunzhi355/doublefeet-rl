"""Run a small native PPO job after checking the generated asset.

Usage: uv run python -m tools.smoke [--task DoubleFeet-Walk-v0]
Runs both tasks by default, in separate subprocesses. Two iterations validate
integration only; they cannot establish standing or walking ability.
"""

import argparse
import subprocess
import sys

from tools.check_usd import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("DoubleFeet-Stand-v0", "DoubleFeet-Walk-v0", "DoubleFeet-LineFollow-v0")
    )
    args = parser.parse_args()
    check()
    tasks = [args.task] if args.task else ["DoubleFeet-Stand-v0", "DoubleFeet-Walk-v0"]
    for task in tasks:
        # Launch the installed CLI via this exact interpreter, not a different PATH environment.
        command = [
            sys.executable,
            "-m",
            "isaaclab",
            "train",
            "--task",
            task,
            "--rl_library",
            "rsl_rl",
            "--num_envs",
            "4",
            "--max_iterations",
            "2",
            "--seed",
            "43",
            "--run_name",
            "smoke",
            "--viz",
            "none",
            "physics=newton_mjwarp",
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
