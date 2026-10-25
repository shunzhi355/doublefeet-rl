"""Hash-checked offline startup/steady trace analysis; never erases startup peaks."""

import argparse
import json
import subprocess
from pathlib import Path

from tools.probe_physics_impacts import trace_summary
from tools.train_payload import sha


def describe_windows(trace, foot_ids, dt):
    import torch

    split = round(1.0 / dt)
    if not 0 < split < len(trace["active"]):
        raise ValueError("Need more than one second of trace")
    result = {"all_first_episode_samples": trace_summary(trace, foot_ids, dt)}
    for name, span in (("startup_first1s", slice(0, split)), ("after_first1s", slice(split, None))):
        window = {k: v[span] for k, v in trace.items()}
        if not window["active"].any():
            result[name] = {"no_active_samples": True}
            continue
        result[name] = trace_summary(window, foot_ids, dt)
        effort = window["motor_effort"][window["active"].bool()]
        result[name]["motor_effort_rms_by_channel_Nm"] = effort.square().mean(0).sqrt().tolist()
    value = trace["normal_force"].clone()
    value[~trace["active"].bool()] = -1
    tick, env, channel = torch.unravel_index(value.argmax(), value.shape)
    result["largest_force_sample_location"] = {
        "time_s": (int(tick) + 1) * dt,
        "environment": int(env),
        "sensor_index": int(channel),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fresh analysis path required; never rewrite original reports")
    root = Path(__file__).resolve().parents[1]
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip():
        raise ValueError("Commit analysis code first")
    import torch

    manifest_path = args.run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "awaiting_analysis" or len(manifest["results"]) != 4:
        raise ValueError("All four fixed diagnostic cases required")
    result = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "source_sha256": sha(__file__),
        "summary_helper_sha256": sha(root / "tools/probe_physics_impacts.py"),
        "manifest_sha256": sha(manifest_path),
        "results": [],
        "accepted": False,
        "hardware_qualified": False,
        "scope": "Offline decomposition only. Full original peak retained, startup is explicitly "
        "reported and is not waived. Post1s comparison is diagnostic, not a new acceptance gate. "
        "500Hz sampled net body normal force; no measured servo thermal/contact calibration.",
    }
    for case in manifest["results"]:
        path = args.run / (case["name"] + ".json")
        if sha(path) != case["report_sha256"]:
            raise ValueError("Original report changed")
        data = json.loads(path.read_text())
        if sha(path.with_suffix(".pt")) != data["trace_sha256"]:
            raise ValueError("Original trace changed")
        trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        windows = describe_windows(trace, data["foot_sensor_indices_right_left"], 0.002)
        if windows["all_first_episode_samples"] != data["summary"]:
            raise ValueError("Recomputed full summary contradicts original")
        result["results"].append(
            {
                "name": case["name"],
                "report_sha256": sha(path),
                "trace_sha256": data["trace_sha256"],
                "windows": windows,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("ANALYSIS", args.output, sha(args.output))


if __name__ == "__main__":
    main()
