"""Validate sensors/dynamics, then start a bounded camera-guided PPO training job.

Do not bypass a failed dynamics check: a completed PPO update is not evidence of
physically meaningful training. This launcher never operates real hardware.
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from tools.check_usd import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error("Environment and iteration counts must be positive")
    root = Path(__file__).resolve().parents[1]
    check()
    subprocess.run(
        [sys.executable, "-m", "tools.validate_line", "--steps", "100"],
        cwd=root, check=True,
    )
    command = [
        sys.executable, "-m", "isaaclab", "train",
        "--task", "DoubleFeet-LineFollow-v0", "--rl_library", "rsl_rl",
        "--num_envs", str(args.num_envs), "--max_iterations", str(args.iterations),
        "--seed", str(args.seed), "--experiment_name", "doublefeet_line",
        "--run_name", "camera_imu_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
        "--viz", "none", "physics=newton_mjwarp",
    ]
    print("Starting:", " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
