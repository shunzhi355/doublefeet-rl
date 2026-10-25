"""Repeat a fixed development control on two frozen sources; never trains or promotes."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Use a unique safe name")
    root = Path(__file__).resolve().parents[1]
    parents = [json.loads(p.read_text()) for p in (args.old_manifest, args.new_manifest)]
    old, new = parents
    if old["status"] != "awaiting_analysis" or new["status"] not in ("error", "awaiting_analysis"):
        raise ValueError("Require completed parent and completed or failed control reference")
    checkpoint = Path(old["candidate"])
    new_checkpoint = (
        new["candidate"] if new["status"] == "awaiting_analysis" else new["resume_checkpoint"]
    )
    if sha(checkpoint) != old["candidate_sha256"] or sha(Path(new_checkpoint)) != sha(checkpoint):
        raise ValueError("Controls must use identical checkpoint bytes")
    for item in parents:
        if not all(
            sha(Path(item["frozen_root"]) / k) == v for k, v in item["source_hashes"].items()
        ):
            raise ValueError("Frozen source has changed")
    out = root / "outputs" / args.name
    out.mkdir(exist_ok=False)
    frozen, hashes, _ = freeze_source(root, out)
    candidate = frozen / "outputs/robust_inputs/control_repeat_parent.pt"
    shutil.copy2(checkpoint, candidate)
    manifest = {
        "status": "evaluating",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "source_hashes": hashes,
        "candidate": str(candidate),
        "candidate_sha256": sha(candidate),
        "source_manifests": [
            {"path": str(p), "sha256": sha(p)} for p in (args.old_manifest, args.new_manifest)
        ],
        "design": (
            "Two fixed repetitions on each frozen reference, old1,new1,old2,new2. "
            "References may be identical for a same-source repeatability audit. "
            "Same seed3301 and original mixed-walk case. No best-repeat selection, training, "
            "gate changes or independent holdout use."
        ),
        "results": [],
        "accepted": False,
        "hardware_qualified": False,
    }

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for repeat in (1, 2):
            for label, parent in zip(("old", "new"), parents, strict=True):
                case = next(c for c in parent["cases"] if c["name"] == "mixed_walk")
                run_root = Path(parent["frozen_root"])
                name = f"{label}_{repeat}"
                report = out / (name + ".json")
                command = [
                    sys.executable,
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
                command += [arg for item in case["overrides"] for arg in ("--override", item)]
                manifest.update(current_job=name, command=command)
                save()
                environment = dict(
                    os.environ, PYTHONPATH=str(run_root / "src") + os.pathsep + str(run_root)
                )
                with (out / (name + ".log")).open("x", encoding="utf-8") as log:
                    subprocess.run(
                        command,
                        cwd=run_root,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                result = json.loads(report.read_text())
                manifest["results"].append(
                    {
                        "name": name,
                        "source_commit": parent["source_commit"],
                        "report_sha256": sha(report),
                        "passed": passed_starts(case, result),
                    }
                )
                save()
        for parent in parents:
            assert all(
                sha(Path(parent["frozen_root"]) / k) == v
                for k, v in parent["source_hashes"].items()
            )
        assert all(sha(frozen / k) == v for k, v in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
