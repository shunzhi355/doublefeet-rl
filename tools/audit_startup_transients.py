"""Frozen two-second startup contrasts; never trains or qualifies a controller."""

import argparse
import json
import math
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from doublefeet_rl.parameters import model_metadata
from tools.prepare_robustness import MODEL_SHA, PAYLOAD_SHA
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, observation_task


def startup_plan(usd, baseline, current):
    result = []
    for mixed in (False, True):
        for memory, model, label in ((False, baseline, "baseline"), (True, current, "current")):
            settings = overrides(usd, 2.5, yaw=0, overflow_weight=200)
            if mixed:
                settings += policy_noise_overrides(2)
            task = observation_task(
                "DoubleFeet-RobustWalk-v3" if mixed else "DoubleFeet-CommandWalk-v2",
                memory=memory,
            )
            for neutral in (0., .1):
                pair = label + ("_mixed" if mixed else "_nominal")
                result.append({
                    "name": pair + ("_neutral100ms" if neutral else "_immediate"),
                    "pair": pair, "task": task, "checkpoint": str(model),
                    "seconds": 2, "num_envs": 8, "seed": 3347,
                    "startup_neutral_seconds": neutral, "overrides": settings,
                })
    return result


def clearance_plan(usd, baseline, current):
    """Diagnostic0/2mm initial height only; never change the original default plan."""
    result = []
    height = model_metadata()["nominal_root_height_m"]
    for original in startup_plan(usd, baseline, current):
        if original["startup_neutral_seconds"]:
            continue
        for clearance in (.002, 0.):
            result.append(original | {
                "name": original["pair"] + ("_clearance2mm" if clearance else "_clearance0mm"),
                "spawn_clearance_m": clearance,
                "overrides": [*original["overrides"],
                              f"env.scene.robot.init_state.pos=[0.0,0.0,{height + clearance}]"],
            })
    return result


def validate_clearance_report(case, report):
    clearance = case["spawn_clearance_m"]
    if isinstance(clearance, bool) or clearance not in (0., .002):
        raise ValueError("Only fixed0/2mm startup contrasts are supported")
    state = report.get("initial_state", {})
    roots = state.get("root_xyz_relative", [])
    soles = state.get("sole_minimum_height_right_left_m", [])
    if (state.get("sole_names_right_left") != ["right_foot", "left_foot"]
            or len(roots) != case["num_envs"] or len(soles) != case["num_envs"]):
        raise ValueError("Missing actual root/sole startup geometry")
    target = model_metadata()["nominal_root_height_m"] + clearance
    for root, sole in zip(roots, soles, strict=True):
        if (len(root) != 3 or len(sole) != 2
                or any(not math.isfinite(x) for x in [*root, *sole])
                or abs(root[2] - target) > 1e-6
                or any(abs(x - clearance) > 1e-5 for x in sole)):
            raise ValueError("Actual root/sole clearance differs from requested initialization")


def compare_clearance_initial(high, low):
    """Require all other actual state/parameters/noisy observations to stay identical."""
    compare_initial(high, low)  # reject missing evidence before field comparisons
    left, right = (deepcopy(x["initial_state"]) for x in (high, low))
    required = ("root_xyz_relative", "sole_minimum_height_right_left_m")
    if any(key not in x for x in (left, right) for key in required):
        raise ValueError("Missing actual clearance records")
    drops = []
    for a, b in zip(left["root_xyz_relative"], right["root_xyz_relative"], strict=True):
        drops.append(a[2] - b[2])
    for a, b in zip(left["sole_minimum_height_right_left_m"],
                    right["sole_minimum_height_right_left_m"], strict=True):
        drops.extend(x - y for x, y in zip(a, b, strict=True))
    for state in (left, right):
        state["root_xyz_relative"] = [row[:2] for row in state["root_xyz_relative"]]
        state.pop("sole_minimum_height_right_left_m")
    return {
        "domain_equal": high["initial_domain"] == low["initial_domain"],
        "other_actual_state_equal": left == right,
        "root_and_both_soles_lowered_2mm": bool(drops) and all(
            math.isfinite(x) and abs(x - .002) <= 1e-6 for x in drops),
        "common_observation_prefix_equal": high["initial_observation"]["common_prefix220"]
        == low["initial_observation"]["common_prefix220"],
    }


def validate_startup_report(case, report, checksum):
    for key in ("task", "seconds", "num_envs", "seed", "overrides", "startup_neutral_seconds"):
        if report.get(key) != case[key]:
            raise ValueError("Startup report provenance mismatch: " + key)
    if (report.get("checkpoint_sha256") != checksum
            or report.get("observations_corruption") is not True
            or report.get("policy_deterministic") is not True
            or report.get("initial_snapshot_preserves_rng_counters_history_actions_observation")
            is not True):
        raise ValueError("Missing startup model/read-only provenance")
    if any(not isinstance(report.get(k), dict) or not report[k]
           for k in ("initial_domain", "initial_state", "initial_observation")):
        raise ValueError("Actual initial state must be recorded")
    dimension = 270 if "Memory" in case["task"] else 220
    if report["initial_observation"].get("shape") != [case["num_envs"], dimension]:
        raise ValueError("Wrong observation contract")
    count = round(case["startup_neutral_seconds"] / .02)
    if report.get("startup_neutral_policy_ticks") != count:
        raise ValueError("Incorrect neutral tick count")
    commands = report.get("startup_commands_first10_policy_ticks", [])
    if len(commands) != 10:
        raise ValueError("Need all ten startup command samples")
    for i, row in enumerate(commands):
        if row["step"] != i or abs(row["time_s"] - i * .02) > 1e-8:
            raise ValueError("Startup command clock changed")
        for name in ("raw", "issued"):
            values = row[name]
            if (len(values) != case["num_envs"] or any(len(x) != 10 for x in values)
                    or any(not math.isfinite(v) for env in values for v in env)):
                raise ValueError("Invalid startup command dimensions/values")
        if i < count:
            if any(v != 0 for env in row["issued"] for v in env):
                raise ValueError("Non-neutral request in diagnostic prefix")
        elif row["issued"] != row["raw"]:
            raise ValueError("Policy request changed after diagnostic prefix")


def compare_initial(left, right):
    """Keep missing evidence distinct from equality; report physical and noisy state separately."""
    keys = ("initial_domain", "initial_state", "initial_observation")
    if any(not isinstance(x.get(k), dict) or not x[k] for x in (left, right) for k in keys):
        raise ValueError("Cannot assert pairing from missing initial records")
    return {
        "domain_equal": left["initial_domain"] == right["initial_domain"],
        "state_equal": left["initial_state"] == right["initial_state"],
        "common_observation_prefix_equal": left["initial_observation"]["common_prefix220"]
        == right["initial_observation"]["common_prefix220"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--spawn-clearance-contrast", action="store_true",
                        help="Separate diagnostic:2mm versus0mm, immediate requests in both")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Use a unique safe name")
    root = Path(__file__).resolve().parents[1]
    parent = json.loads(args.parent_manifest.read_text())
    if (parent.get("status") != "awaiting_analysis"
            or parent.get("observation_contract") != "v5_requested_action_memory_270"
            or len(parent.get("cases", [])) != 4):
        raise ValueError("Require a completed four-case memory-policy development run")
    checkpoint = Path(parent["candidate"])
    if sha(checkpoint) != parent["candidate_sha256"]:
        raise ValueError("Candidate changed")
    for case in parent["cases"]:
        row = next(x for x in parent["results"] if x["name"] == "after_" + case["name"])
        path = args.parent_manifest.parent / (row["name"] + ".json")
        if sha(path) != row["report_sha256"]:
            raise ValueError("Parent report changed")
    output = root / "outputs" / args.name
    output.mkdir(exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    current = frozen / "outputs/robust_inputs/startup_candidate.pt"
    shutil.copy2(checkpoint, current)
    baseline = frozen / "outputs/robust_inputs/baseline_10687.pt"
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(baseline) == MODEL_SHA and sha(usd) == PAYLOAD_SHA
    make_plan = clearance_plan if args.spawn_clearance_contrast else startup_plan
    plan = make_plan(usd, baseline, current)
    manifest = {
        "status": "evaluating", "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "source_hashes": hashes, "candidate": str(current), "candidate_sha256": sha(current),
        "parent_manifest_sha256": sha(args.parent_manifest), "cases": plan, "results": [],
        "intervention_pairs": [], "cross_model_initial_comparisons": [],
        "accepted": False, "hardware_qualified": False,
        "spawn_clearance_contrast": args.spawn_clearance_contrast,
        "design": (
        "Eight fixed2s8env cases,seed3347. Baseline/current nominal/mixed,each explicit2mm "
        "versus0mm initial sole clearance. Immediate unchanged actor requests in both. "
        "NoiseON,all samples fromtime0retained. Verify actual root/sole heights and unchanged "
        "otherstate/domain/common220observation. Not new formal initialization, gait "
        "qualification, pose-reset recovery or waiver of old startup impacts."
        if args.spawn_clearance_contrast else
        "Eight fixed2s8env startup cases, seed3347. Baseline/current nominal/mixed, "
        "each immediate versus100msneutral requests. NoiseON, unchanged2mmspawn clearance, "
        "commands/gait/filter/limits and clock; all samples fromtime0retained. "
        "Not a new control policy, gait qualification, reset-based recovery or safety waiver."),
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    completed = {}
    save()
    try:
        for case in plan:
            path = output / (case["name"] + ".json")
            checksum = sha(case["checkpoint"])
            command = [sys.executable, "-u", "-m", "tools.probe_physics_impacts",
                       "--task", case["task"], "--checkpoint", case["checkpoint"],
                       "--checkpoint-sha256", checksum, "--seconds", str(case["seconds"]),
                       "--num-envs", str(case["num_envs"]), "--seed", str(case["seed"]),
                       "--startup-neutral-seconds", str(case["startup_neutral_seconds"]),
                       "--output", str(path)]
            command += [arg for item in case["overrides"] for arg in ("--override", item)]
            manifest.update(current_job=case["name"], command=command)
            save()
            with path.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(command, cwd=frozen, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            data = json.loads(path.read_text())
            validate_startup_report(case, data, checksum)
            if args.spawn_clearance_contrast:
                validate_clearance_report(case, data)
            assert sha(path.with_suffix(".pt")) == data["trace_sha256"]
            completed[case["name"]] = data
            manifest["results"].append({"name": case["name"], "report_sha256": sha(path),
                                        "survivors": data["survivors"]})
            second = (case["spawn_clearance_m"] == 0 if args.spawn_clearance_contrast
                      else bool(case["startup_neutral_seconds"]))
            if second:
                pair = (compare_clearance_initial(completed[case["pair"] + "_clearance2mm"], data)
                        if args.spawn_clearance_contrast else
                        compare_initial(completed[case["pair"] + "_immediate"], data))
                manifest["intervention_pairs"].append({"pair": case["pair"], **pair})
                save()
                if not all(pair.values()):
                    raise ValueError("Unexpected startup pair difference; retain both reports")
            save()
        suffixes = ("_clearance2mm", "_clearance0mm") if args.spawn_clearance_contrast else (
            "_immediate",)
        for suffix in suffixes:
            for domain in ("nominal", "mixed"):
                pair = compare_initial(completed["baseline_" + domain + suffix],
                                       completed["current_" + domain + suffix])
                manifest["cross_model_initial_comparisons"].append(
                    {"domain": domain, "mode": suffix, **pair})
        assert all(sha(frozen / k) == v for k, v in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
