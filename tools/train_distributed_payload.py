"""One reviewed600-update continuation on the estimated full-box payload; no promotion."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.audit_loading62 import POLICIES
from tools.diagnose_payload63 import diagnostic_cases
from tools.diagnose_robustness import evaluation_command
from tools.mixture_checks import verify_mixture_preflight
from tools.refine_payload import assess, overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import freeze_source, training_setup

FULL_SHA = "5c9333069beac0611df20ecf7e6b9db22b76991b102fff7a98eb67aa9d73aca0"
CONTRAST_SHA = "5aba53b4523ff5e1b8ca62ccd9917bb7864b7dcb72d00400169822f724293f57"


def setup(usd):
    _, settings = training_setup("soft_landing_matched_control", usd)
    return 119, [*settings, *policy_noise_overrides(2)]


def development_cases(assets):
    usd = Path(assets) / "centered_full_box.usd"
    basic = []
    for name, task, seed, line, mixed in (
        ("mixed_walk", "DoubleFeet-MemoryRobustWalk-v5", 3301, False, True),
        ("nominal_walk", "DoubleFeet-MemoryCommandWalk-v5", 3302, False, False),
        ("mixed_line", "DoubleFeet-MemoryRobustLineFollow-v5", 3311, True, True),
        ("nominal_line", "DoubleFeet-MemoryLineFollow-v5", 3312, True, False),
    ):
        basic.append(
            dict(
                name=name,
                group="distributed_payload_development",
                task=task,
                seed=seed,
                seconds=150 if line else 30,
                num_envs=8 if line else 16,
                minimum_laps=int(line),
                overrides=overrides(
                    usd,
                    2.5,
                    line=line,
                    yaw=0.0,
                    overflow_weight=200,
                    far_consistency_gate=0.35,
                    direction_filter=True,
                )
                + (policy_noise_overrides(2) if mixed else []),
            )
        )
    extended = [
        c
        for c in diagnostic_cases(assets, mixed=True)
        if c["name"] not in ("centered_full_box_straight", "centered_full_box_line")
    ]
    return basic, extended


def validate_review(review):
    assert review["status"] == "completed_all168_original_starts_recomputed"
    assert review["attempts"] == review["survivors"] == 168
    assert review["original_gate_failures_exact"] and not review["gates_relaxed"]
    assert review["source_hashes_all448_verified"] and review["all12_motion_receipts_verified"]
    assert review["no_training"] and not review["accepted"] and not review["hardware_qualified"]
    assert review["distribution_results"] == {
        "original_point": dict(passed=55, attempts=56, survivors=56),
        "centered_half_box": dict(passed=52, attempts=56, survivors=56),
        "centered_full_box": dict(passed=43, attempts=56, survivors=56),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--contrast-review", type=Path, required=True)
    parser.add_argument("--native-test-log", type=Path, required=True)
    parser.add_argument("--mixture-preflight", type=Path)
    parser.add_argument("--mixture-preflight-sha256")
    parser.add_argument("--previous-fullbox-review", type=Path)
    parser.add_argument("--cycle-drift", action="store_true")
    parser.add_argument("--previous-mixture-review", type=Path)
    parser.add_argument("--cycle-drift-weight", type=float, choices=(-.25, -1.), default=-.25)
    parser.add_argument("--previous-cycle-review", type=Path)
    parser.add_argument("--cycle-state-critic", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe run name required")
    if (args.cycle_drift_weight == -1. or args.cycle_state_critic) != bool(
        args.previous_cycle_review
    ) or (
        args.cycle_drift_weight != -.25 and not args.cycle_drift
    ):
        parser.error("Stronger cycle-drift weight requires the complete reviewed67 continuation")
    if args.cycle_state_critic and (not args.cycle_drift or args.cycle_drift_weight != -.25):
        parser.error("Cycle-state critic requires the original-.25 reward and complete67 review")
    if args.previous_cycle_review:
        assert sha(args.previous_cycle_review) == (
            "31cfa88001391dbc17a4db12617edd67a271f0ef11a9f1184cf991d2b0025a43"
        )
        previous_cycle = json.loads(args.previous_cycle_review.read_text())
        assert previous_cycle["cycle_lateral_drift"]
        assert previous_cycle["passed"] == 153
        assert previous_cycle["attempts"] == previous_cycle["survivors"] == 192
        assert previous_cycle["all208_raw_metric_records_recomputed"]
        assert previous_cycle["original_gate_decisions_exact"] and not previous_cycle["accepted"]
        assert sha(args.previous_cycle_review.parent / "manifest.json") == (
            previous_cycle["manifest_sha256"]
        )
    if args.cycle_drift != bool(args.previous_mixture_review) or (
        args.cycle_drift and not args.mixture_preflight
    ):
        parser.error("Cycle drift requires reviewed66 and verified mixture construction")
    if args.cycle_drift:
        assert sha(args.previous_mixture_review) == (
            "de564c64ee0f03ac1f988f0ae23cfa191336f2c9eb1b7d09b8293db64cd26eb3"
        )
        previous = json.loads(args.previous_mixture_review.read_text())
        assert previous["passed"] == 151 and previous["attempts"] == previous["survivors"] == 192
        assert previous["all208_raw_metric_records_recomputed"] and not previous["accepted"]
        assert sha(args.previous_mixture_review.parent / "manifest.json") == (
            previous["manifest_sha256"]
        )
    assert sha(args.contrast_review) == CONTRAST_SHA
    mixture_review = None
    if any((args.mixture_preflight, args.mixture_preflight_sha256, args.previous_fullbox_review)):
        assert all(
            (args.mixture_preflight, args.mixture_preflight_sha256, args.previous_fullbox_review)
        )
        assert sha(args.mixture_preflight) == args.mixture_preflight_sha256
        assert (
            sha(args.previous_fullbox_review)
            == "df7068acdf3cef56c1a6d57a95df2b32ced9bb5501d1dfa92ce73ecbb86679a4"
        )
        mixture_review = verify_mixture_preflight(
            args.mixture_preflight,
            args.previous_fullbox_review.parent / "probe_payload_curriculum.json",
        )
    review = json.loads(args.contrast_review.read_text())
    validate_review(review)
    contrast = args.contrast_review.resolve().parent
    assert sha(contrast / "manifest.json") == review["manifest_sha256"]
    contrast_manifest = json.loads((contrast / "manifest.json").read_text())
    assert contrast_manifest["status"] == "awaiting_analysis"
    assert all(
        sha(contrast / "frozen" / n) == h for n, h in contrast_manifest["source_hashes"].items()
    )
    test_log = args.native_test_log.read_text()
    assert " passed" in test_log and " failed" not in test_log and "ERROR " not in test_log
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    parent_name, parent_sha, policy_sha = POLICIES["61"]
    parent_path = root / "outputs" / parent_name / "manifest.json"
    assert sha(parent_path) == parent_sha
    parent = json.loads(parent_path.read_text())
    assert parent["status"] == "awaiting_analysis" and sha(parent["candidate"]) == policy_sha
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assets = frozen / "outputs/payload63_estimates"
    assets.mkdir()
    for name in ("original_point", "centered_half_box", "centered_full_box"):
        source = contrast / "frozen/outputs/payload63_estimates" / (name + ".usd")
        metadata = json.loads(source.with_suffix(".json").read_text())
        assert sha(source) == metadata["payload_sha256"]
        for path in (source, source.with_suffix(".json")):
            shutil.copy2(path, assets / path.name)
    usd = assets / "centered_full_box.usd"
    assert sha(usd) == FULL_SHA
    resume = frozen / "outputs/robust_inputs/payload65_parent61.pt"
    shutil.copy2(parent["candidate"], resume)
    assert sha(resume) == policy_sha
    for source, name in (
        (args.contrast_review, "contrast_review.json"),
        (contrast / "manifest.json", "contrast_manifest.json"),
        (parent_path, "parent_manifest.json"),
        (args.native_test_log, "native_tests.log"),
    ):
        shutil.copy2(source, output / name)
    ref_case = next(
        c for c in contrast_manifest["cases"] if c["name"] == "centered_full_box_straight"
    )
    ref_result = next(r for r in contrast_manifest["results"] if r["name"] == ref_case["name"])
    reference_path = contrast / (ref_case["name"] + ".json")
    assert sha(reference_path) == ref_result["report_sha256"]
    shutil.copy2(reference_path, output / "control_reference64.json")
    reference = json.loads(reference_path.read_text())
    seed, settings = setup(usd)
    training_task = "DoubleFeet-SupportYawMemoryWalk-v7"
    if mixture_review is not None:
        training_task = "DoubleFeet-InertiaMixtureMemoryWalk-v11"
        settings += ["env.events.payload_distribution.params.metadata_directory=" + str(assets)]
        for source, name in (
            (args.previous_fullbox_review, "previous_fullbox_review.json"),
            (args.mixture_preflight, "mixture_preflight_manifest.json"),
        ):
            shutil.copy2(source, output / name)
        with (output / "mixture_preflight_review.json").open("x") as stream:
            json.dump(mixture_review, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if args.cycle_drift:
        training_task = "DoubleFeet-CycleDriftMemoryWalk-v12"
        shutil.copy2(args.previous_mixture_review, output / "previous_mixture_review.json")
        if args.cycle_drift_weight != -.25:
            settings += [f"env.rewards.cycle_lateral_drift.weight={args.cycle_drift_weight}"]
            shutil.copy2(args.previous_cycle_review, output / "previous_cycle_review.json")
    source_resume, resume_sha = resume, policy_sha
    if args.cycle_state_critic:
        import torch

        from tools.cycle_critic_checkpoint import expand_cycle_checkpoint

        training_task = "DoubleFeet-CycleStateMemoryWalk-v13"
        resume = frozen / "outputs/robust_inputs/payload72_parent61_critic98.pt"
        assert not resume.exists()
        torch.save(expand_cycle_checkpoint(
            torch.load(source_resume, map_location="cpu", weights_only=False)
        ), resume)
        resume_sha = sha(resume)
        shutil.copy2(args.previous_cycle_review, output / "previous_cycle_review.json")
    basic, extended = development_cases(assets)
    manifest = dict(
        status="preflight",
        started_utc=datetime.now(UTC).isoformat(),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        parent_manifest_sha256=parent_sha,
        resume_checkpoint=str(resume),
        resume_sha256=resume_sha,
        contrast_review_sha256=CONTRAST_SHA,
        payload_sha256=FULL_SHA,
        observation_contract="v5_requested_action_memory_270",
        training_task=training_task,
        training_seed=seed,
        training_num_envs=512,
        iterations=600,
        training_overrides=settings,
        cases=basic,
        extended_cases=extended,
        results=[],
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        independent3600_unconsumed=True,
        scope="One fixed terminal continuation from61, same v7 objective/control/domain ranges. "
        "Full-box CAD estimate only; seed119.25%nominal/75%mixed;2x actor noise. "
        "All192 predeclared development starts retained, no intermediate checkpoint selection. "
        "This is a sensitivity adaptation, not measured real payload calibration.",
    )
    if mixture_review is not None:
        manifest.update(
            inertia_mixture=True,
            mixture_preflight_sha256=args.mixture_preflight_sha256,
            scope="Same61parent/seed119/v7 reward/600update budget as65; "
            "only startup physical distribution is mixed within existing joint domain strata. "
            "No changes to192 original development starts, gates or nominal/random ranges. "
            "Three estimates, not calibrated real inertia bounds.",
        )
    if args.cycle_drift:
        manifest.update(
            cycle_lateral_drift=True,
            cycle_lateral_drift_weight=args.cycle_drift_weight,
            previous_mixture_review_sha256=sha(args.previous_mixture_review),
            scope="Same61 parent/seed119/600 updates/512 worlds/startup mixtures as66. "
            "Only additional reward:50sample mean body-lateral velocity error, scale.003m/s, "
            f"weight{args.cycle_drift_weight}, unweighted cap25, after a full1Hz cycle. "
            "No new actor/critic inputs, "
            "camera/control/domain changes or gate changes. All192 development starts retained.",
        )
    if args.cycle_state_critic:
        manifest.update(
            cycle_state_critic=True,
            source_resume_checkpoint=str(source_resume), source_resume_sha256=policy_sha,
            previous_cycle_review_sha256=sha(args.previous_cycle_review),
            training_critic_dimension=98, actor_dimension=270,
            scope="Same61 parent/seed119/600 updates/512 worlds/v12-.25 reward and mixture as67. "
            "Only critic receives ordered50-error reward queue plus fill fraction; actor270, "
            "all physical/controller/domain settings and192 development gates unchanged. "
            "New critic columns and corresponding Adam moments initialized0; existing weights, "
            "moments and steps preserved. Full98-input checkpoint retained; v5 inference "
            "loads its deterministic actor only, with no critic or optimizer evaluation use.",
        )

    def save():
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )

    def run(name, command):
        manifest["current_job"] = name
        save()
        with (output / (name + ".log")).open("x") as log:
            subprocess.run(
                command,
                cwd=frozen,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def evaluate(phase, checkpoint, cases):
        for case in cases:
            name = phase + "_" + case["name"]
            path, trace = output / (name + ".json"), output / (name + "_motion.npz")
            run(
                name,
                evaluation_command(sys.executable, case, checkpoint, path)
                + ["--initial-state-audit", "--motion-trace", str(trace)],
            )
            report = json.loads(path.read_text())
            result = assess(case, report, checkpoint)
            result.update(name=name, report_sha256=sha(path), motion_sha256=sha(trace))
            manifest["results"].append(result)
            save()

    save()
    try:
        probe_command = (
            [sys.executable, "-u", "-m", "tools.probe_cycle_critic",
             "--source-checkpoint", str(source_resume), "--source-sha256", policy_sha,
             "--checkpoint", str(resume), "--checkpoint-sha256", resume_sha,
             "--output", str(output / "probe_learning_rate.json"),
             *[arg for item in settings for arg in ("--override", item)]]
            if args.cycle_state_critic else
            [
                sys.executable,
                "-u",
                "-m",
                "tools.probe_learning_rate",
                "--source-checkpoint",
                str(resume),
                "--source-sha256",
                policy_sha,
                "--checkpoint",
                str(resume),
                "--checkpoint-sha256",
                policy_sha,
                "--unchanged",
                "--audit-exploration03",
                "--task",
                manifest["training_task"],
                "--output",
                str(output / "probe_learning_rate.json"),
                *[arg for item in settings for arg in ("--override", item)],
            ]
        )
        run("probe_learning_rate", probe_command)
        lr = json.loads((output / "probe_learning_rate.json").read_text())
        assert lr["accepted_preflight"]
        if args.cycle_state_critic:
            assert lr["actor_parameters_exact"]
            assert lr["all512x200_reward_windows_and_ordered_critic_states_recomputed"]
        else:
            assert lr["same_observation_actor_outputs_exact"]
        assert lr["checkpoint_sha256"] == resume_sha
        assert lr["exploration03_audit"]["effective_training_std"] == 0.03
        manifest["learning_rate_probe_sha256"] = sha(output / "probe_learning_rate.json")
        run(
            "probe_payload_curriculum",
            [
                sys.executable,
                "-u",
                "-m",
                "tools.probe_robustness",
                "--task",
                manifest["training_task"],
                "--num-envs",
                "512",
                "--nominal-fraction",
                ".25",
                "--mu-range",
                ".65",
                "1.1",
                "--mu-split",
                ".8",
                "--mu-endpoint-focus",
                "--upper-mu-lag-focus",
                "--endpoint-lag-rehearsal",
                "--upper-gyro-lag-focus",
                "--usd",
                str(usd),
                "--usd-sha256",
                FULL_SHA,
                "--payload-metadata",
                str(usd.with_suffix(".json")),
                "--metadata-sha256",
                sha(usd.with_suffix(".json")),
                *(
                    ["--distribution-metadata-directory", str(assets)]
                    if mixture_review is not None
                    else []
                ),
                "--output",
                str(output / "probe_payload_curriculum.json"),
            ],
        )
        probe = json.loads((output / "probe_payload_curriculum.json").read_text())
        assert probe["accepted_preflight"] and probe["payload_runtime"]["num_envs"] == 512
        assert probe["payload_runtime"]["all_full_tensors_and_com_verified"]
        manifest["payload_probe_sha256"] = sha(output / "probe_payload_curriculum.json")
        if args.cycle_drift and not args.cycle_state_critic:
            run(
                "probe_cycle_drift",
                [sys.executable, "-u", "-m", "tools.probe_cycle_drift",
                 "--checkpoint", str(resume), "--checkpoint-sha256", policy_sha,
                 "--expected-weight", str(args.cycle_drift_weight),
                 "--output", str(output / "probe_cycle_drift.json"),
                 *[arg for item in settings for arg in ("--override", item)]],
            )
            drift = json.loads((output / "probe_cycle_drift.json").read_text())
            assert drift["accepted_preflight"]
            assert drift["all512x200_cpu_window_recomputations_passed"]
            manifest["cycle_drift_probe_sha256"] = sha(output / "probe_cycle_drift.json")
        manifest["status"] = "baseline_evaluation"
        evaluate("before", resume, basic[:1])
        control = json.loads((output / "before_mixed_walk.json").read_text())
        paired = compare_initial(reference, control, {})
        assert all(paired.values()), paired
        assert manifest["results"][-1]["passed"] == ref_result["passed"]
        assert [r["stage_failures"] for r in control["per_environment"]] == [
            r["stage_failures"] for r in reference["per_environment"]
        ]
        manifest["new_asset_control_pairing"] = paired
        manifest["control_source"] = (
            "round64 same policy/same estimated full-box; not old-point parent physics"
        )
        manifest["status"] = "training"
        run(
            "train",
            [
                sys.executable,
                "-u",
                "-m",
                "tools.train_iteration",
                "--task",
                manifest["training_task"],
                "--name",
                args.name,
                "--iterations",
                "600",
                "--num-envs",
                "512",
                "--eval-num-envs",
                "512",
                "--seed",
                str(seed),
                "--checkpoint",
                str(resume),
                *[arg for item in settings for arg in ("--override", item)],
            ],
        )
        inner = json.loads(
            (frozen / "outputs/iterations" / args.name / "manifest.json").read_text()
        )
        candidate = Path(inner["checkpoint"])
        import torch

        checkpoint = torch.load(candidate, map_location="cpu", weights_only=False)
        assert all(g["lr"] == 1.5e-5 for g in checkpoint["optimizer_state_dict"]["param_groups"])
        assert torch.equal(
            checkpoint["actor_state_dict"]["distribution.std_param"], torch.full((10,), 0.04)
        )
        manifest.update(
            status="evaluating", candidate=str(candidate), candidate_sha256=sha(candidate)
        )
        evaluate("after", candidate, basic)
        evaluate("after_extended", candidate, extended)
        assert all(sha(frozen / n) == h for n, h in hashes.items())
        assert sha(resume) == resume_sha and sha(source_resume) == policy_sha
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    main()
