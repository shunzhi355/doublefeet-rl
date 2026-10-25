"""Frozen2.5s observer replay of an existing failed transition; no search or training."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.train_payload import sha
from tools.train_robustness import freeze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Unique safe name required")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Original checkpoint changed")
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / args.name
    output.mkdir(exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    candidate = frozen / "outputs/robust_inputs/recovery_contact_parent.pt"
    shutil.copy2(args.checkpoint, candidate)
    poses = frozen / "outputs/robust_inputs/recovery_states_v1.json"
    pose_sha = "3ea4ae9e4139a8b371e727023e9cc623159814636d6c966545cbcb10258e5be1"
    if sha(poses) != pose_sha:
        raise ValueError("Require the previously settled native fallen poses")
    report = output / "contact_audit.json"
    command = [
        sys.executable,
        "-u",
        "-m",
        "tools.evaluate_recovery",
        "--checkpoint",
        str(candidate),
        "--checkpoint-sha256",
        sha(candidate),
        "--poses",
        str(poses),
        "--poses-sha256",
        pose_sha,
        "--seed",
        "3442",
        "--num-envs",
        "28",
        "--seconds",
        "2.5",
        "--home-transition",
        "--contact-audit",
        "--output",
        str(report),
    ]
    manifest = {
        "status": "evaluating",
        "source_hashes": hashes,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "candidate": str(candidate),
        "candidate_sha256": sha(candidate),
        "poses_sha256": pose_sha,
        "command": command,
        "scope": "Short observer-only replay of existing recovery01+neutral transition. "
        "Same3442seed28starts and original controls/limits; only contact/body snapshots added. "
        "No search, no learning, no new target trajectory, no standing qualification. "
        "Sensor owned buffers are read without extra contact-history updates.",
        "accepted": False,
        "hardware_qualified": False,
        "recovery_qualified": False,
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        with (output / "contact_audit.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=frozen,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        data = json.loads(report.read_text())
        assert data["short_contact_audit"] and data["seconds"] == 2.5
        assert all(
            s["contact_history_unchanged"] for s in data["switch_states"] + data["final_states"]
        )
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        manifest.update(
            status="awaiting_analysis",
            report_sha256=sha(report),
            switch_snapshots=len(data["switch_states"]),
        )
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
