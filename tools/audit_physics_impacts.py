"""Freeze a paired baseline/candidate500Hz observational diagnostic, never qualify."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.prepare_robustness import MODEL_SHA, PAYLOAD_SHA
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, observation_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Use a unique safe name")
    root = Path(__file__).resolve().parents[1]
    parent = json.loads(args.parent_manifest.read_text())
    if parent["status"] != "awaiting_analysis":
        raise ValueError("Completed reviewed parent required")
    checkpoint = Path(parent["candidate"])
    if sha(checkpoint) != parent["candidate_sha256"]:
        raise ValueError("Candidate changed")
    output = root / "outputs" / args.name
    output.mkdir(exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    current = frozen / "outputs/robust_inputs/impact_candidate.pt"
    shutil.copy2(checkpoint, current)
    baseline = frozen / "outputs/robust_inputs/baseline_10687.pt"
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(baseline) == MODEL_SHA and sha(usd) == PAYLOAD_SHA
    manifest = {
        "status": "evaluating",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "source_hashes": hashes,
        "candidate": str(current),
        "candidate_sha256": sha(current),
        "parent_manifest_sha256": sha(args.parent_manifest),
        "design": "Four fixed paired10s8env cases: baseline/current nominal/mixed, seed3347. "
        "All actor observation noise ON. Observer records existing500Hz native steps without "
        "updating contact history, action, reward or observation state. "
        "Diagnostic not qualification.",
        "accepted": False,
        "hardware_qualified": False,
        "results": [],
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for mixed in (False, True):
            for memory, model, label in ((False, baseline, "baseline"), (True, current, "current")):
                name = label + ("_mixed" if mixed else "_nominal")
                task = observation_task(
                    "DoubleFeet-RobustWalk-v3" if mixed else "DoubleFeet-CommandWalk-v2",
                    memory=memory,
                )
                settings = overrides(usd, 2.5, yaw=0, overflow_weight=200)
                if mixed:
                    settings += policy_noise_overrides(2)
                report = output / (name + ".json")
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.probe_physics_impacts",
                    "--task",
                    task,
                    "--checkpoint",
                    str(model),
                    "--checkpoint-sha256",
                    sha(model),
                    "--seconds",
                    "10",
                    "--num-envs",
                    "8",
                    "--seed",
                    "3347",
                    "--output",
                    str(report),
                ]
                command += [arg for item in settings for arg in ("--override", item)]
                manifest.update(current_job=name, command=command)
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
                data = json.loads(report.read_text())
                manifest["results"].append(
                    {"name": name, "report_sha256": sha(report), "survivors": data["survivors"]}
                )
                save()
        assert all(sha(frozen / k) == v for k, v in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
