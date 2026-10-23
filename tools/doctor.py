"""Check whether this machine can run the pinned Newton/MJWarp training workflow."""

import platform
import shutil
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    failures = []
    print(f"Platform: {platform.platform()}\nPython: {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 12):
        failures.append("Training requires Python 3.12.")
    if platform.system() == "Linux":
        libc, version = platform.libc_ver()
        print(f"libc: {libc} {version}")
        if libc == "glibc" and tuple(map(int, version.split(".")[:2])) < (2, 35):
            failures.append("usd-exchange 2.3.0 requires glibc >= 2.35 (e.g. Ubuntu 22.04+).")
    for package, wanted in (
        ("isaaclab", "3.0.0rc1"),
        ("torch", "2.11.0"),
        ("newton", "1.5.0"),
        ("rsl-rl-lib", "5.4.1"),
    ):
        try:
            installed = metadata.version(package)
            print(f"{package}: {installed}")
            if installed.split("+")[0] != wanted:
                failures.append(f"{package}: expected {wanted}; use uv sync --locked.")
        except metadata.PackageNotFoundError:
            failures.append(f"Missing {package}; use uv sync --locked.")
    if util.find_spec("torch"):
        import torch

        print(f"CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            failures.append("CUDA unavailable; this project targets GPU MJWarp training.")
    binary = shutil.which("nvidia-smi")
    if binary:
        subprocess.run(
            [binary, "--query-gpu=name,memory.free,driver_version", "--format=csv"], check=False
        )
    asset = ROOT / "src/doublefeet_rl/assets/data/doublefeet/robot.usd"
    if not asset.is_file():
        failures.append("Missing robot.usd; run uv run --group assets python -m tools.prepare_usd.")
    try:
        entries = metadata.entry_points(group="isaaclab.tasks")
        if not any(e.value == "doublefeet_rl.tasks" for e in entries):
            failures.append("DoubleFeet task package is not installed; run uv sync --locked.")
    except Exception as exc:
        failures.append(f"Entry point inspection failed: {exc}")
    for message in failures:
        print(f"[NEEDS ATTENTION] {message}")
    if not failures:
        print("Prerequisites found. Next run model checks, zero-agent and PPO smoke tests.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
