"""Twelve fixed native500Hz loading diagnostics; never learn, qualify or deploy."""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from tools.analyze_physics_impacts import describe_windows
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source

POLICIES = {
    "61": (
        "robust61_exploration03_small_step_20261027",
        "fce7d1a8c42b6a3ea1084fd2cd4c460617983c25e2c208aa63589922a69260d5",
        "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872",
    ),
    "62a": (
        "robust62a_soft_landing_matched_control_20261027",
        "1598730ceb67e61ee6ecc95b31bf76a117f0179d917d3d0d8709894feb874f5c",
        "8ef462e6e8c9e06b8b98db0faa0e1a5da4685070cf995b4a45bbcb6dd8ddf2be",
    ),
    "62b": (
        "robust62b_soft_landing_small_step_20261027",
        "f0196e75e5b3296df11adb868561df42b759b4239aff77b1a2f103053d06bc88",
        "288529ac7b8222f5bdf0d3b911f27d8f5af6d987cd517ee864861a4181859d5c",
    ),
}
SUITES = ("factors_turns", "interactions", "feedback_delays", "exposed_mixed_lines")
PROBE_SHA = "d2d6bd608f4cbff3da6898bfca07566f6b94aabaf03e1da622136b9f763fcff1"
WINDOW_SHA = "5ed3cefa36704128cf67e0fe69b66e78ca4673546b73f395af0878980baa2c9d"


def loading_plan(usd):
    """Old straight diagnostics plus explicitly mixed, not historical nominal, turns."""
    rows = [
        ("nominal_straight", False, 3347, 8, 10, 0.0),
        ("mixed_straight", True, 3347, 8, 10, 0.0),
        ("mixed_yaw_positive", True, 3349, 16, 30, 0.08),
        ("mixed_yaw_negative", True, 3350, 16, 30, -0.08),
    ]
    return [
        dict(
            name=n,
            task="DoubleFeet-MemoryRobustWalk-v5" if mixed else "DoubleFeet-MemoryCommandWalk-v5",
            seed=seed,
            num_envs=envs,
            seconds=seconds,
            startup_neutral_seconds=0,
            overrides=overrides(usd, 2.5, yaw=yaw, overflow_weight=200)
            + policy_noise_overrides(2 if mixed else 1),
        )
        for n, mixed, seed, envs, seconds, yaw in rows
    ]


def initial_pairing(control, variant):
    """Only fields the unchanged observer actually records; no full RNG claim."""
    keys = ("initial_domain", "initial_state", "initial_observation")
    if any(k not in r for k in keys for r in (control, variant)):
        raise ValueError("Missing recorded initial state")
    return {k + "_equal": control[k] == variant[k] for k in keys}


def validate_loading(case, report, model_sha, trace):
    import torch

    expected = {
        k: case[k]
        for k in ("task", "seed", "num_envs", "seconds", "overrides", "startup_neutral_seconds")
    }
    expected |= dict(
        checkpoint_sha256=model_sha,
        source_sha256=PROBE_SHA,
        observations_corruption=True,
        policy_deterministic=True,
        startup_neutral_policy_ticks=0,
        accepted=False,
        hardware_qualified=False,
        initial_snapshot_preserves_rng_counters_history_actions_observation=True,
    )
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Loading report provenance mismatch")
    ticks, n = round(case["seconds"] / 0.002), case["num_envs"]
    assert set(trace) == {"normal_force", "joint_velocity", "motor_effort", "active"}
    assert trace["active"].shape == (ticks, n) and trace["active"].dtype == torch.bool
    assert trace["active"][0].all() and not ((~trace["active"][:-1]) & trace["active"][1:]).any()
    assert trace["normal_force"].shape == (ticks, n, len(report["sensor_names"]))
    assert trace["joint_velocity"].shape == (ticks, n, 10)
    assert trace["motor_effort"].shape == (ticks, n, 10)
    assert report["initial_observation"]["shape"] == [n, 270]
    assert len(report["initial_observation"]["common_prefix220"]) == n
    assert all(len(row) == 220 for row in report["initial_observation"]["common_prefix220"])
    assert report["sensor_history_timestamp_action_unchanged_checks"] == ticks // 10
    assert len(report["first_episode_failures"]) == n
    assert report["survivors"] == sum(not x for x in report["first_episode_failures"])
    assert math.isfinite(report["boundary_force_max_error_N"])
    assert len(report["startup_commands_first10_policy_ticks"]) == 10
    assert all(c["raw"] == c["issued"] for c in report["startup_commands_first10_policy_ticks"])
    windows = describe_windows(trace, report["foot_sensor_indices_right_left"], 0.002)
    assert windows["all_first_episode_samples"] == report["summary"]
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--review-file", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh explicit safe name required")
    root = Path(__file__).resolve().parents[1]
    assert sha(root / "tools/probe_physics_impacts.py") == PROBE_SHA
    assert sha(root / "tools/analyze_physics_impacts.py") == WINDOW_SHA
    assert sha(args.review_file) == args.review_sha256
    review = json.loads(args.review_file.read_text(encoding="utf-8"))
    assert review["all928_development_records_reviewed"] is True
    assert review["loading62_plan_approved"] is True
    assert not review["accepted"] and not review["hardware_qualified"]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    expected_names = {f"diag62{a}_{s}_20261027" for a in ("a", "b") for s in SUITES}
    assert {r["run"] for r in review["extended_suites"]} == expected_names
    assert len(review["extended_suites"]) == 8
    for item in review["extended_suites"]:
        run = root / "outputs" / item["run"]
        assert sha(run / "manifest.json") == item["manifest_sha256"]
        assert sha(run / "independent_review.json") == item["review_sha256"]
        m = json.loads((run / "manifest.json").read_text())
        assert m["status"] == "awaiting_analysis"
        assert len(m["source_hashes"]) == 425 and all(
            sha(run / "frozen" / n) == h for n, h in m["source_hashes"].items()
        )
    sources = {}
    for version, (name, manifest_sha, model_sha) in POLICIES.items():
        mp = root / "outputs" / name / "manifest.json"
        assert sha(mp) == manifest_sha
        m = json.loads(mp.read_text())
        assert (
            m["status"] == "awaiting_analysis"
            and sha(m["candidate"]) == m["candidate_sha256"] == model_sha
        )
        sources[version] = (mp, Path(m["candidate"]))
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    shutil.copy2(args.review_file, output / "prior_review.json")
    models = {}
    for version, (mp, model) in sources.items():
        target = frozen / "outputs/robust_inputs" / f"loading_model{version}.pt"
        shutil.copy2(model, target)
        assert sha(target) == POLICIES[version][2]
        models[version] = target
        shutil.copy2(mp, output / f"reference{version}_manifest.json")
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
    cases = loading_plan(usd)
    jobs = [
        dict(name=f"{case['name']}_model{v}", policy=v, case=case)
        for case in cases
        for v in POLICIES
    ]
    manifest = dict(
        status="evaluating",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        candidate=str(models["62b"]),
        candidate_sha256=POLICIES["62b"][2],
        models={v: str(p) for v, p in models.items()},
        model_hashes={v: p[2] for v, p in POLICIES.items()},
        prior_review_sha256=args.review_sha256,
        probe_sha256=PROBE_SHA,
        windows_helper_sha256=WINDOW_SHA,
        jobs=jobs,
        results=[],
        no_training=True,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        scope="Twelve fixed500Hz development loading checks. Straight3347 original8env10s; "
        "mixed turns3349/3350 each16env30s, intentionally not original nominal turns. "
        "All startup and first-failing samples retained. No exact full-state/RNG/future "
        "trajectory pairing,500Hz yaw/corner speed, physical safety threshold "
        "or real loading claim.",
    )

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    controls = {}
    try:
        import torch

        for job in jobs:
            v, case = job["policy"], job["case"]
            rp = output / (job["name"] + ".json")
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.probe_physics_impacts",
                "--task",
                case["task"],
                "--checkpoint",
                str(models[v]),
                "--checkpoint-sha256",
                POLICIES[v][2],
                "--seconds",
                str(case["seconds"]),
                "--num-envs",
                str(case["num_envs"]),
                "--seed",
                str(case["seed"]),
                "--startup-neutral-seconds",
                "0",
                "--output",
                str(rp),
            ]
            command += [part for setting in case["overrides"] for part in ("--override", setting)]
            manifest.update(current_job=job["name"], current_command=command)
            save()
            with rp.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            report = json.loads(rp.read_text())
            assert sha(rp.with_suffix(".pt")) == report["trace_sha256"]
            trace = torch.load(rp.with_suffix(".pt"), map_location="cpu", weights_only=True)
            windows = validate_loading(case, report, POLICIES[v][2], trace)
            controls.setdefault(case["name"], report)
            pairing = initial_pairing(controls[case["name"]], report)
            assert all(pairing.values())
            manifest["results"].append(
                dict(
                    name=job["name"],
                    report_sha256=sha(rp),
                    trace_sha256=report["trace_sha256"],
                    survivors=report["survivors"],
                    initial_recorded_pairing=pairing,
                    windows=windows,
                )
            )
            save()
        assert all(sha(frozen / n) == h for n, h in hashes.items())
        assert all(sha(p) == POLICIES[v][2] for v, p in models.items())
        assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
