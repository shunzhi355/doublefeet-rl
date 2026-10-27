"""One immutable, bounded robustness experiment; analysis is required before another run."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.prepare_robustness import MODEL_SHA, PAYLOAD_SHA
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import passed_starts, sha

FRACTIONAL_GYRO_PROFILES = ("half_gyro_small_step", "three_quarter_gyro_small_step")
SOFT_LANDING_PROFILES = ("soft_landing_matched_control", "soft_landing_small_step")
SUPPORT_YAW_PROFILES = ("support_yaw_small_step", "support_clearance_small_step",
                        "support_clearance_continue", "support_yaw15_small_step",
                        "support_yaw10_matched_control", "yaw_change_small_step",
                        "exploration03_small_step", *SOFT_LANDING_PROFILES)
FULL_GYRO_PROFILES = ("upper_gyro_small_step", "upper_gyro_rehearsal_small_step",
                     *SUPPORT_YAW_PROFILES)
UNCHANGED_SMALL_STEP_PROFILES = (*FULL_GYRO_PROFILES, *FRACTIONAL_GYRO_PROFILES)


def auxiliary_evaluation_size(profile):
    """Match512 training cohorts for fractional focus and the new full-gyro rehearsal."""
    return 512 if profile in (*FRACTIONAL_GYRO_PROFILES, "upper_gyro_rehearsal_small_step",
                             *SUPPORT_YAW_PROFILES) else 16


def training_setup(profile, usd):
    """Keep the training seed separate from evaluation case seeds."""
    if profile in SOFT_LANDING_PROFILES:
        _, settings = training_setup("exploration03_small_step", usd)
        return 118, settings  # Same61parent,600updates; only opt-in v10 reward differs.
    if profile == "exploration03_small_step":
        # Round61: same57parent/117seed/v7/settings/budget as59; sampling only.
        # Preserve stored std_param=.04 and all weights/Adam. Native range
        # clamps effective training std to.03; learn_std remains False.
        seed, settings = training_setup("support_yaw10_matched_control", usd)
        original = "agent.actor.distribution_cfg.std_range=[0.04,0.04]"
        if settings.count(original) != 1:
            raise ValueError("Require exactly one fixed0.04 exploration range")
        return seed, ["agent.actor.distribution_cfg.std_range=[0.03,0.03]"
                      if item == original else item for item in settings]
    if profile == "yaw_change_small_step":
        # Round60: same57parent/117seed/settings/budget as59, one v9 reward addition.
        return training_setup("support_yaw10_matched_control", usd)
    if profile == "support_yaw10_matched_control":
        # Round59: same57 parent/seed117/budget as58r2, but unchanged v7 10% cost.
        # This is a preregistered control, not a favorable rerun of58r2.
        return training_setup("support_yaw15_small_step", usd)
    if profile == "support_yaw15_small_step":
        _, settings = training_setup("support_clearance_continue", usd)
        return 117, settings  # Only the explicitly selected v8 fixed support cost changes.
    if profile == "support_clearance_continue":
        _, settings = training_setup("support_clearance_small_step", usd)
        return 116, settings  # Same v7 objective/domain; one bounded continuation only.
    if profile == "support_clearance_small_step":
        _, settings = training_setup("support_yaw_small_step", usd)
        old = "env.rewards.core_clearance.weight=-6.0"
        if settings.count(old) != 1:
            raise ValueError("Require exactly one unchanged round55 clearance weight")
        return 115, ["env.rewards.core_clearance.weight=-7.0" if item == old else item
                     for item in settings]
    if profile == "support_yaw_small_step":
        _, settings = training_setup("upper_gyro_rehearsal_small_step", usd)
        return 114, settings  # Only the explicitly selected v7 training task changes its reward.
    if profile == "upper_gyro_rehearsal_small_step":
        _, settings = training_setup("upper_gyro_small_step", usd)
        return 113, settings
    if profile == "three_quarter_gyro_small_step":
        _, settings = training_setup("upper_gyro_small_step", usd)
        return 112, [*settings, "env.upper_gyro_lag_three_quarter_focus=True"]
    if profile == "half_gyro_small_step":
        _, settings = training_setup("upper_gyro_small_step", usd)
        return 112, [*settings, "env.upper_gyro_lag_half_focus=True"]
    if profile == "upper_gyro_small_step":
        _, settings = training_setup("endpoint_lag_small_step", usd)
        return 111, [*settings, "env.upper_gyro_lag_focus=True"]
    if profile == "endpoint_lag_small_step":
        _, settings = training_setup("endpoint_lag_rehearsal", usd)
        return 110, [
            "agent.algorithm.learning_rate=0.000015"
            if item.startswith("agent.algorithm.learning_rate=") else item
            for item in settings
        ]
    if profile == "endpoint_lag_rehearsal":
        _, settings = training_setup("upper_mu_lag_focus", usd)
        return 109, [*settings, "env.endpoint_imu_action_lag_focus=True"]
    if profile == "upper_mu_lag_focus":
        _, settings = training_setup("mu_endpoint", usd)
        return 108, [*settings, "env.imu_action_lag_focus=True",
                     "env.imu_action_lag_upper_only=True"]
    if profile == "mu_endpoint":
        _, settings = training_setup("balanced_mu", usd)
        return 107, [*settings, "env.events.physics_material.params.endpoint_focus=True"]
    if profile == "imu_action_lag_focus":
        _, settings = training_setup("balanced_mu", usd)
        return 106, [*settings, "env.imu_action_lag_focus=True"]
    if profile == "balanced_mu":
        _, settings = training_setup("full_mu_rehearsal", usd)
        return 105, [*settings, "env.events.physics_material.params.stratify_at=0.8"]
    if profile == "full_mu_rehearsal":
        _, settings = training_setup("margin_refine", usd)
        return 104, [
            *settings,
            "env.events.physics_material.params.static_friction_range=[0.65,1.1]",
            "env.events.physics_material.params.dynamic_friction_range=[0.65,1.1]",
        ]
    if profile == "low_mu_focus":
        _, settings = training_setup("margin_refine", usd)
        return 103, [
            *settings,
            "env.events.physics_material.params.static_friction_range=[0.65,0.8]",
            "env.events.physics_material.params.dynamic_friction_range=[0.65,0.8]",
        ]
    if profile == "margin_yaw":
        _, settings = training_setup("margin_refine", usd)
        return 102, [
            "env.rewards.yaw_error.weight=-6.0"
            if item.startswith("env.rewards.yaw_error.weight=")
            else item
            for item in settings
        ]
    if profile == "margin_refine":
        _, settings = training_setup("phase_support", usd)
        replacements = {
            "env.rewards.yaw_error.weight": "-5.0",
            "env.rewards.raw_excess.weight": "-1500.0",
            "env.rewards.core_clearance.weight": "-6.0",
        }
        return 101, [
            item.split("=", 1)[0]
            + "="
            + replacements.get(item.split("=", 1)[0], item.split("=", 1)[1])
            for item in settings
        ]
    if profile == "yaw_refine":
        _, settings = training_setup("phase_support", usd)
        return 100, [
            "env.rewards.yaw_error.weight=-6.0"
            if item.startswith("env.rewards.yaw_error.weight=")
            else item
            for item in settings
        ]
    if profile == "phase_support":
        _, settings = training_setup("aligned", usd)
        return 99, [
            "env.rewards.support.weight=-12.0"
            if item.startswith("env.rewards.support.weight=")
            else item
            for item in settings
        ]
    if profile in ("memory", "memory_continue", "aligned"):
        _, settings = training_setup("refresh", usd)
        return {"memory": 96, "memory_continue": 97, "aligned": 98}[profile], settings
    seeds = {"stage1": 91, "anchored": 92, "precision": 93, "barrier": 94, "refresh": 95}
    if profile not in seeds:
        raise ValueError("Unknown reviewed training profile")
    settings = overrides(usd, 2.5, overflow_weight=200)
    if profile == "anchored":
        settings = [
            *overrides(usd, 3.5, overflow_weight=300),
            "env.nominal_fraction=0.25",
            "env.rewards.clearance.weight=-2.0",
        ]
    elif profile in ("precision", "barrier", "refresh"):
        settings = overrides(usd, 4.0, overflow_weight=500)
        replaced = {"agent.actor.distribution_cfg.std_range": "[0.03,0.12]"}
        settings = [
            s.split("=", 1)[0] + "=" + replaced.get(s.split("=", 1)[0], s.split("=", 1)[1])
            for s in settings
        ]
        settings += [
            "env.nominal_fraction=0.25",
            "env.rewards.clearance.weight=-2.0",
            "env.rewards.support.weight=-4.0",
            "agent.algorithm.entropy_coef=0.005",
            "agent.algorithm.desired_kl=0.005",
        ]
        if profile in ("barrier", "refresh"):
            replaced = {
                "env.rewards.forward_error.weight": "-2.0",
                "env.rewards.action_overflow.params.margin": "0.95",
                "agent.actor.distribution_cfg.std_range": "[0.015,0.08]",
                "agent.algorithm.entropy_coef": "0.001",
            }
            settings = [
                s.split("=", 1)[0] + "=" + replaced.get(s.split("=", 1)[0], s.split("=", 1)[1])
                for s in settings
            ]
            settings += [
                "env.rewards.yaw_error.params.tolerance=0.06",
                "env.rewards.core_clearance.weight=-4.0",
                "env.rewards.raw_excess.weight=-500.0",
            ]
            if profile == "refresh":
                settings = [
                    s
                    if not s.startswith("agent.actor.distribution_cfg.std_range=")
                    else "agent.actor.distribution_cfg.std_range=[0.04,0.04]"
                    for s in settings
                ]
                settings += [
                    "agent.actor.distribution_cfg.learn_std=False",
                    "agent.algorithm.schedule=fixed",
                    "agent.algorithm.learning_rate=0.00003",
                ]
    return seeds[profile], settings


def observation_task(task, *, memory=False):
    """Change only the observation family; never silently load270 columns into220."""
    if not memory:
        return task
    mapping = {
        "DoubleFeet-CommandWalk-v2": "DoubleFeet-MemoryCommandWalk-v5",
        "DoubleFeet-LineFollow-v2": "DoubleFeet-MemoryLineFollow-v5",
        "DoubleFeet-RobustWalk-v3": "DoubleFeet-MemoryRobustWalk-v5",
        "DoubleFeet-RobustLineFollow-v3": "DoubleFeet-MemoryRobustLineFollow-v5",
        "DoubleFeet-BarrierWalk-v4": "DoubleFeet-MemoryBarrierWalk-v5",
    }
    if task not in mapping:
        raise ValueError("No reviewed memory task mapping: " + task)
    return mapping[task]


def freeze_source(root, output):
    """Snapshot committed source/assets and checked inputs for every subprocess."""
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip():
        raise ValueError("Commit reviewed experiment code before freezing")
    frozen = output / "frozen"
    frozen.mkdir()
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    hashes = {}
    for name in filter(None, names):
        target = frozen / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
        hashes[name] = sha(target)
    shutil.copytree(root / "outputs/robust_inputs", frozen / "outputs/robust_inputs")
    environment = dict(os.environ, PYTHONPATH=str(frozen / "src") + os.pathsep + str(frozen))
    return frozen, hashes, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--num-envs", type=int, choices=(256, 512), default=256)
    parser.add_argument(
        "--profile",
        choices=(
            "stage1",
            "anchored",
            "precision",
            "barrier",
            "refresh",
            "memory",
            "memory_continue",
            "aligned",
            "phase_support",
            "yaw_refine",
            "margin_refine",
            "margin_yaw",
            "low_mu_focus",
            "full_mu_rehearsal",
            "balanced_mu",
            "imu_action_lag_focus",
            "mu_endpoint",
            "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
            *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
        ),
        default="stage1",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--repeatability-review", type=Path)
    parser.add_argument(
        "--parent-manifest",
        type=Path,
        help="Completed reviewed v5 run required for memory continuation",
    )
    args = parser.parse_args()
    if (
        not args.name.replace("_", "").replace("-", "").isalnum()
        or not 1 <= args.iterations <= 1000
    ):
        parser.error("Use at most1000 updates and a unique safe name")
    if bool(args.checkpoint) != bool(args.checkpoint_sha256):
        parser.error("Explicit resume requires both checkpoint and SHA256")
    if args.profile in SOFT_LANDING_PROFILES and (
            args.checkpoint_sha256 != (
                "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "fce7d1a8c42b6a3ea1084fd2cd4c460617983c25e2c208aa63589922a69260d5")):
        parser.error("Soft-landing pair requires the exact reviewed round61 research parent")
    if args.profile == "exploration03_small_step" and (
            args.checkpoint_sha256 != (
                "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747")):
        parser.error("Exploration03 trial requires the exact reviewed round57 research parent")
    if args.profile == "yaw_change_small_step" and (
            args.checkpoint_sha256 != (
                "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747")):
        parser.error("Yaw-change trial requires the exact reviewed round57 research parent")
    if args.profile == "support_yaw10_matched_control" and (
            args.checkpoint_sha256 != (
                "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747")):
        parser.error("Matched10% control requires the exact reviewed round57 research parent")
    if args.profile == "support_yaw15_small_step" and (
            args.checkpoint_sha256 != (
                "f483583154f2c384c9a403ec250fe7eddb84f8e20668725a7babbca756daa7e4")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "24748505b20ae4d3c5e60b18d8f61089750d65e0b68e9a84775a5e05f9c53747")):
        parser.error("Fixed15% support trial requires the exact reviewed round57 research parent")
    if args.profile == "support_clearance_continue" and (
            args.checkpoint_sha256 != (
                "5f222eeb172c3433eea55994f7854c2b341fa28a8338f3265faeffd5c57890f4")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "d4fb25f4db06d30f59e1b792ec38b6c62ab44344a9cfda213b226ac530516452")):
        parser.error("Clearance continuation requires the exact reviewed round56 research parent")
    if args.profile == "support_clearance_small_step" and (
            args.checkpoint_sha256 != (
                "a4ed8aa044e0a2e0c1e19b291031c9bb19c7b72fac6691724544e3cee313c62e")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "ec7173b8a1108c1ef35de7f31a42117f61f1622cb96967de5dfec5d8f25c95db")):
        parser.error("Clearance repair trial requires the exact reviewed round55 research parent")
    if args.profile == "support_yaw_small_step" and (
            args.checkpoint_sha256 != (
                "bff67e8cce865c1ae51559caa28099ed7829303b7d49499cde6d323c06aa06e1")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "8b511bad490e0796690db0477bc81e89674e6b0ab81dca6767a4eb1c2831c752")):
        parser.error("Support yaw trial requires the exact reviewed round54 parent")
    if args.profile in ("three_quarter_gyro_small_step", "upper_gyro_rehearsal_small_step") and (
            args.checkpoint_sha256 != (
                "598282fb62e463b182da780bf2d72be85f9187368ab6dcd5d45dd4bc09d07799")
            or not args.parent_manifest
            or sha(args.parent_manifest) != (
                "06dcd9a740622075e2719f1fe69f9f2b4a5901f90a8ce19d6f0712dd5fd75eef")):
        parser.error("This bounded comparison requires the exact reviewed round51 parent")
    if args.profile != "stage1" and not args.checkpoint:
        parser.error("Refinement requires the reviewed parent checkpoint")
    if (args.profile in UNCHANGED_SMALL_STEP_PROFILES
            and (args.num_envs != 512 or args.iterations != 600)):
        parser.error("Gyro focus is a reviewed512-environment600-update experiment")
    if args.profile in (
        "memory_continue",
        "aligned",
        "phase_support",
        "yaw_refine",
        "margin_refine",
        "margin_yaw",
        "low_mu_focus",
        "full_mu_rehearsal",
        "balanced_mu",
        "imu_action_lag_focus",
        "mu_endpoint",
        "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
        *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
    ):
        if not args.parent_manifest:
            parser.error("Memory continuation requires its completed parent manifest")
        if sha(args.checkpoint) != args.checkpoint_sha256:
            raise ValueError("Continuation source checkpoint checksum mismatch")
        parent = json.loads(args.parent_manifest.read_text())
        if (
            parent.get("status") != "awaiting_analysis"
            or parent.get("observation_contract") != "v5_requested_action_memory_270"
            or parent.get("candidate_sha256") != args.checkpoint_sha256
            or Path(parent["candidate"]).resolve() != args.checkpoint.resolve()
            or len(parent.get("cases", [])) != 4
            or {c["name"] for c in parent["cases"]}
            != {"mixed_walk", "nominal_walk", "mixed_line", "nominal_line"}
            or {r["name"] for r in parent["results"] if r["name"].startswith("after_")}
            != {"after_mixed_walk", "after_nominal_walk", "after_mixed_line", "after_nominal_line"}
        ):
            raise ValueError(
                "Require complete four-case v5 parent provenance, not an unreviewed midrun"
            )
        rows = {r["name"]: r for r in parent["results"]}
        for case in parent["cases"]:
            name = "after_" + case["name"]
            path = args.parent_manifest.parent / (name + ".json")
            if sha(path) != rows[name]["report_sha256"]:
                raise ValueError("Original parent report has changed: " + name)
            report = json.loads(path.read_text())
            if (
                report["checkpoint"] != parent["candidate"]
                or report["task"] != case["task"]
                or passed_starts(case, report) != rows[name]["passed"]
            ):
                raise ValueError("Parent summary contradicts its original report: " + name)
        import torch

        from doublefeet_rl.command_scaling import _validate_mlp

        checked = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        _validate_mlp(checked["actor_state_dict"], 270, 10, True)
        _validate_mlp(checked["critic_state_dict"], 47, 1, False)
        if any(
            not torch.isfinite(t).all()
            for key in ("actor_state_dict", "critic_state_dict")
            for t in checked[key].values()
        ):
            raise ValueError("Nonfinite continuation model")
        if not torch.allclose(
            checked["actor_state_dict"]["distribution.std_param"], torch.full((10,), 0.04)
        ) or any(g["lr"] != (1.5e-5 if args.profile in UNCHANGED_SMALL_STEP_PROFILES else 3e-5)
                 for g in checked["optimizer_state_dict"]["param_groups"]):
            raise ValueError(
                "Continuation must preserve the reviewed fixed exploration and optimizer"
            )
    elif args.parent_manifest:
        parser.error("Parent-manifest is currently only supported for memory continuation")
    if args.profile == "refresh":
        metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
        if (
            metadata.get("output_sha256") != args.checkpoint_sha256
            or not metadata.get("actor_and_critic_mean_bitwise_preserved")
            or not metadata.get("optimizer_moments_reset")
            or metadata.get("training_std") != 0.04
            or metadata.get("training_lr") != 3e-5
        ):
            raise ValueError("Refresh profile requires the explicitly verified training-only input")
    if args.profile == "memory":
        metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
        if (
            metadata.get("output_sha256") != args.checkpoint_sha256
            or metadata.get("observation_contract") != "v5_requested_action_memory_270"
            or not metadata.get("old_input_columns_and_other_mlp_weights_preserved")
            or not metadata.get("new_input_columns_zero")
            or not metadata.get("double_precision_equivalence_checked")
            or not metadata.get("optimizer_moments_reset")
            or metadata.get("training_std") != 0.04
            or metadata.get("training_lr") != 3e-5
        ):
            raise ValueError("Memory profile requires a verified zero-column conversion")
    root = Path(__file__).resolve().parents[1]
    control_review = control_reference = None
    if args.repeatability_review:
        if args.profile in ("balanced_mu", "imu_action_lag_focus", "mu_endpoint",
                            "upper_mu_lag_focus", "endpoint_lag_rehearsal",
                            "endpoint_lag_small_step", *FULL_GYRO_PROFILES,
                            "half_gyro_small_step", "three_quarter_gyro_small_step"):
            parser.error("This profile requires strict parent control, no repeatability exception")
        if args.profile not in (
            "memory_continue",
            "aligned",
            "phase_support",
            "yaw_refine",
            "margin_refine",
            "margin_yaw",
            "low_mu_focus",
            "full_mu_rehearsal",
        ):
            parser.error("A repeatability review requires a completed continuation parent")
        from tools.control_repeatability import load_review

        control_review, control_reference = load_review(
            root, args.repeatability_review, args.parent_manifest, parent
        )
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip():
        raise ValueError("Commit reviewed experiment code before freezing")
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    usd = frozen / "outputs/robust_inputs/base_plus1kg.usd"
    training_seed, setup = training_setup(args.profile, usd)
    training_task = (
        "DoubleFeet-BarrierWalk-v4"
        if args.profile
        in (
            "barrier",
            "refresh",
            "memory",
            "memory_continue",
            "aligned",
            "phase_support",
            "yaw_refine",
            "margin_refine",
            "margin_yaw",
            "low_mu_focus",
            "full_mu_rehearsal",
            "balanced_mu",
            "imu_action_lag_focus",
            "mu_endpoint",
            "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
            *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
        )
        else "DoubleFeet-RobustWalk-v3"
    )
    memory = args.profile in (
        "memory",
        "memory_continue",
        "aligned",
        "phase_support",
        "yaw_refine",
        "margin_refine",
        "margin_yaw",
        "low_mu_focus",
        "full_mu_rehearsal",
        "balanced_mu",
        "imu_action_lag_focus",
        "mu_endpoint",
        "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
        *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
    )
    training_task = observation_task(training_task, memory=memory)
    if args.profile in (
        "aligned", "phase_support", "yaw_refine", "margin_refine", "margin_yaw", "low_mu_focus",
        "full_mu_rehearsal", "balanced_mu", "imu_action_lag_focus", "mu_endpoint",
        "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
        *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
    ):
        training_task = "DoubleFeet-AlignedMemoryWalk-v6"
    if args.profile in SUPPORT_YAW_PROFILES:
        training_task = ("DoubleFeet-SupportYaw15MemoryWalk-v8"
                         if args.profile == "support_yaw15_small_step"
                         else "DoubleFeet-SupportYawMemoryWalk-v7")
    if args.profile == "yaw_change_small_step":
        training_task = "DoubleFeet-YawChangeMemoryWalk-v9"
    if args.profile == "soft_landing_small_step":
        training_task = "DoubleFeet-SoftLandingMemoryWalk-v10"
    baseline = frozen / "outputs/robust_inputs/baseline_10687.pt"
    assert sha(usd) == PAYLOAD_SHA and sha(baseline) == MODEL_SHA
    resume = baseline
    if args.checkpoint:
        assert sha(args.checkpoint) == args.checkpoint_sha256
        resume = frozen / "outputs/robust_inputs/resume.pt"
        shutil.copy2(args.checkpoint, resume)
    training_resume = resume
    learning_rate_derivation = None
    if args.profile == "endpoint_lag_small_step":
        import torch

        from tools.learning_rate_checks import compare_lr_only, retarget_checkpoint

        original = torch.load(resume, map_location="cpu", weights_only=False)
        training_resume = frozen / "outputs/robust_inputs/training_resume.pt"
        torch.save(retarget_checkpoint(original), training_resume)
        reloaded = torch.load(training_resume, map_location="cpu", weights_only=False)
        learning_rate_derivation = {
            **compare_lr_only(original, reloaded),
            "source_sha256": sha(resume), "checkpoint_sha256": sha(training_resume),
        }
        assert sha(resume) == args.checkpoint_sha256
    if args.parent_manifest:
        shutil.copy2(args.parent_manifest, output / "parent_manifest.json")
    if args.repeatability_review:
        shutil.copy2(args.repeatability_review, output / "control_repeatability_review.json")
        shutil.copy2(
            args.parent_manifest.parent / "after_mixed_walk.json", output / "control_reference.json"
        )
        audit_dir = output / "control_repeatability_audit"
        audit_dir.mkdir()
        for path in (root / control_review["audit_manifest"]).parent.glob("*.json"):
            shutil.copy2(path, audit_dir / path.name)
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = {
        "status": "preflight",
        "started_utc": datetime.now(UTC).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "source_hashes": hashes,
        "frozen_root": str(frozen),
        "arguments": arguments,
        "training_seed": training_seed,
        "training_task": training_task,
        "training_num_envs": args.num_envs,
        "observation_contract": "v5_requested_action_memory_270" if memory else "v2_scaled_220",
        "baseline_sha256": MODEL_SHA,
        "resume_sha256": sha(resume),
        "resume_checkpoint": str(resume),
        "training_resume_checkpoint": str(training_resume),
        "training_resume_sha256": sha(training_resume),
        "learning_rate_derivation": learning_rate_derivation,
        "parent_manifest_sha256": sha(args.parent_manifest) if args.parent_manifest else None,
        "payload_sha256": PAYLOAD_SHA,
        "hardware_qualified": False,
        "accepted": False,
        "repeatability_review_sha256": (
            sha(args.repeatability_review) if args.repeatability_review else None
        ),
        "cases": [],
        "results": [],
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def run(name, command):
        manifest["current_job"] = name
        save()
        with (output / f"{name}.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=frozen,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    noise = policy_noise_overrides(2)
    manifest["training_overrides"] = [*setup, *noise]
    for label, task, line, seed in (
        ("mixed_walk", "DoubleFeet-RobustWalk-v3", False, 3301),
        ("nominal_walk", "DoubleFeet-CommandWalk-v2", False, 3302),
        ("mixed_line", "DoubleFeet-RobustLineFollow-v3", True, 3311),
        ("nominal_line", "DoubleFeet-LineFollow-v2", True, 3312),
    ):
        manifest["cases"].append(
            {
                "name": label,
                "task": observation_task(task, memory=memory),
                "seed": seed,
                "num_envs": 8 if line else 16,
                "seconds": 150 if line else 30,
                "overrides": [
                    *overrides(
                        usd,
                        2.5,
                        line=line,
                        yaw=0.0,
                        overflow_weight=200,
                        far_consistency_gate=0.35,
                        direction_filter=True,
                    ),
                    *(noise if label.startswith("mixed") else []),
                ],
            }
        )

    def evaluate(phase, checkpoint, selected):
        for case in selected:
            name = phase + "_" + case["name"]
            path = output / (name + ".json")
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
                str(path),
            ]
            for item in case["overrides"]:
                command += ["--override", item]
            run(name, command)
            report = json.loads(path.read_text())
            assert report["checkpoint"] == str(checkpoint)
            assert report["overrides"] == case["overrides"] and report["observations_corruption"]
            manifest["results"].append(
                {
                    "name": name,
                    "passed": passed_starts(case, report),
                    "attempts": case["num_envs"],
                    "report_sha256": sha(path),
                }
            )
            save()

    save()
    try:
        if learning_rate_derivation is not None or args.profile in UNCHANGED_SMALL_STEP_PROFILES:
            run("probe_learning_rate", [
                sys.executable, "-u", "-m", "tools.probe_learning_rate",
                "--source-checkpoint", str(resume), "--source-sha256", sha(resume),
                "--checkpoint", str(training_resume),
                "--checkpoint-sha256", sha(training_resume),
                "--output", str(output / "probe_learning_rate.json"),
                *(["--unchanged"] if args.profile in UNCHANGED_SMALL_STEP_PROFILES else []),
                *(["--task", training_task] if args.profile in SUPPORT_YAW_PROFILES else []),
                *(["--audit-exploration03"] if args.profile in (
                    "exploration03_small_step", *SOFT_LANDING_PROFILES) else []),
                *[arg for item in [*setup, *noise] for arg in ("--override", item)],
            ])
            lr_path = output / "probe_learning_rate.json"
            lr_report = json.loads(lr_path.read_text())
            assert lr_report["accepted_preflight"]
            assert lr_report["checkpoint_sha256"] == sha(training_resume)
            if args.profile in ("exploration03_small_step", *SOFT_LANDING_PROFILES):
                audit = lr_report["exploration03_audit"]
                assert audit["effective_training_std"] == .03
                assert audit["stored_std_parameter"] == .04
                assert audit["mean_parameters_unchanged"] and audit["cache_restored"]
                manifest["training_exploration"] = audit
            if args.profile == "soft_landing_small_step":
                audit = lr_report["soft_landing_audit"]
                assert audit["native_formula_exact"] and audit["read_only_verified"]
                assert audit["weight"] == -.25 and audit["no_contact_sensor_reads"]
                manifest["soft_landing_audit"] = audit
            manifest["learning_rate_probe_sha256"] = sha(lr_path)
            save()
        if args.profile == "yaw_change_small_step":
            run("probe_yaw_change", [
                sys.executable, "-u", "-m", "tools.probe_yaw_change",
                "--checkpoint", str(training_resume),
                "--checkpoint-sha256", sha(training_resume),
                "--output", str(output / "probe_yaw_change.json"),
                *[arg for item in [*setup, *noise] for arg in ("--override", item)],
            ])
            yaw_report = json.loads((output / "probe_yaw_change.json").read_text())
            assert yaw_report["accepted_preflight"] and yaw_report["real_step_cost_exact"]
            manifest["yaw_change_probe_sha256"] = sha(output / "probe_yaw_change.json")
            save()
        if args.profile in SOFT_LANDING_PROFILES:
            # Isolated v10 preflight for BOTH arms; no state/RNG/optimizer is shared
            # with either later training process. The control still trains v7 only.
            run("probe_soft_landing", [
                sys.executable, "-u", "-m", "tools.probe_soft_landing",
                "--checkpoint", str(training_resume),
                "--checkpoint-sha256", sha(training_resume),
                "--output", str(output / "probe_soft_landing.json"),
                *[arg for item in [*setup, *noise] for arg in ("--override", item)],
            ])
            report = json.loads((output / "probe_soft_landing.json").read_text())
            assert report["accepted_preflight"] and report["native_formula_all512x100_exact"]
            assert report["minimum_corner_geometry_matches_existing"]
            manifest["soft_landing_probe_sha256"] = sha(output / "probe_soft_landing.json")
            manifest["soft_landing_probe_task"] = report["task"]
            save()
        if memory:
            run(
                "probe_memory",
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.probe_action_memory",
                    "--checkpoint",
                    str(resume),
                    "--checkpoint-sha256",
                    sha(resume),
                    "--output",
                    str(output / "probe_memory.json"),
                    *(
                        ["--trained-policy"]
                        if args.profile
                        in (
                            "memory_continue",
                            "aligned",
                            "phase_support",
                            "yaw_refine",
                            "margin_refine",
                            "margin_yaw",
                            "low_mu_focus",
                            "full_mu_rehearsal",
                            "balanced_mu",
                            "imu_action_lag_focus",
                            "mu_endpoint",
                            "upper_mu_lag_focus", "endpoint_lag_rehearsal",
                            "endpoint_lag_small_step", *FULL_GYRO_PROFILES,
                            "half_gyro_small_step", "three_quarter_gyro_small_step",
                        )
                        else []
                    ),
                ],
            )
        for task, label in (
            (training_task, "walk"),
            (observation_task("DoubleFeet-RobustLineFollow-v3", memory=memory), "line"),
        ):
            run(
                "probe_" + label,
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.probe_robustness",
                    "--task",
                    task,
                    "--output",
                    str(output / ("probe_" + label + ".json")),
                ],
            )
        if args.profile != "stage1":
            run(
                "probe_anchor",
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.probe_robustness",
                    "--task",
                    training_task,
                    "--nominal-fraction",
                    ".25",
                    "--output",
                    str(output / "probe_anchor.json"),
                ],
            )
        if args.profile in ("low_mu_focus", "full_mu_rehearsal", "balanced_mu",
                            "imu_action_lag_focus", "mu_endpoint", "upper_mu_lag_focus",
                            "endpoint_lag_rehearsal", "endpoint_lag_small_step",
                            *FULL_GYRO_PROFILES, *FRACTIONAL_GYRO_PROFILES):
            run(
                "probe_friction_curriculum",
                [
                    sys.executable, "-u", "-m", "tools.probe_robustness",
                    "--task", training_task, "--mu-range", "0.65",
                    "0.8" if args.profile == "low_mu_focus" else "1.1",
                    "--nominal-fraction", "0.25",
                    *(["--mu-split", "0.8", "--num-envs", "512"]
                      if args.profile in ("balanced_mu", "imu_action_lag_focus", "mu_endpoint",
                                          "upper_mu_lag_focus", "endpoint_lag_rehearsal",
                                          "endpoint_lag_small_step", *FULL_GYRO_PROFILES,
                                          "half_gyro_small_step", "three_quarter_gyro_small_step")
                      else []),
                    "--output", str(output / "probe_friction_curriculum.json"),
                ],
            )
        if args.profile == "imu_action_lag_focus":
            from tools.lag_focus_checks import compare_lag_focus_probes

            run("probe_joint_lag_focus", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--imu-action-lag-focus", "--output", str(output / "probe_joint_lag_focus.json"),
            ])
            off, on = (output / name for name in (
                "probe_friction_curriculum.json", "probe_joint_lag_focus.json"))
            manifest["joint_lag_probe_comparison"] = {
                **compare_lag_focus_probes(json.loads(off.read_text()), json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile in ("mu_endpoint", "upper_mu_lag_focus", "endpoint_lag_rehearsal",
                            "endpoint_lag_small_step", *FULL_GYRO_PROFILES,
                            "half_gyro_small_step", "three_quarter_gyro_small_step"):
            from tools.endpoint_checks import compare_endpoint_probes

            run("probe_mu_endpoint", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--output", str(output / "probe_mu_endpoint.json"),
            ])
            off, on = (output / name for name in (
                "probe_friction_curriculum.json", "probe_mu_endpoint.json"))
            manifest["endpoint_probe_comparison"] = {
                **compare_endpoint_probes(json.loads(off.read_text()), json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile in ("upper_mu_lag_focus", "endpoint_lag_rehearsal",
                            "endpoint_lag_small_step", *FULL_GYRO_PROFILES,
                            "half_gyro_small_step", "three_quarter_gyro_small_step"):
            from tools.lag_focus_checks import compare_upper_lag_probes

            run("probe_upper_mu_lag", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--upper-mu-lag-focus",
                "--output", str(output / "probe_upper_mu_lag.json"),
            ])
            off, on = (output / name for name in (
                "probe_mu_endpoint.json", "probe_upper_mu_lag.json"))
            manifest["upper_lag_probe_comparison"] = {
                **compare_upper_lag_probes(json.loads(off.read_text()), json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile in ("endpoint_lag_rehearsal", "endpoint_lag_small_step",
                            *FULL_GYRO_PROFILES, *FRACTIONAL_GYRO_PROFILES):
            from tools.lag_focus_checks import compare_endpoint_lag_probes

            run("probe_endpoint_lag_rehearsal", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--upper-mu-lag-focus", "--endpoint-lag-rehearsal",
                "--output", str(output / "probe_endpoint_lag_rehearsal.json"),
            ])
            off, on = (output / name for name in (
                "probe_upper_mu_lag.json", "probe_endpoint_lag_rehearsal.json"))
            manifest["endpoint_lag_probe_comparison"] = {
                **compare_endpoint_lag_probes(json.loads(off.read_text()),
                                              json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile in UNCHANGED_SMALL_STEP_PROFILES:
            from tools.lag_focus_checks import compare_upper_gyro_probes

            run("probe_upper_gyro_lag", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--upper-mu-lag-focus", "--endpoint-lag-rehearsal",
                "--upper-gyro-lag-focus", "--output", str(output / "probe_upper_gyro_lag.json"),
            ])
            off, on = (output / name for name in (
                "probe_endpoint_lag_rehearsal.json", "probe_upper_gyro_lag.json"))
            manifest["upper_gyro_probe_comparison"] = {
                **compare_upper_gyro_probes(json.loads(off.read_text()),
                                          json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile in FRACTIONAL_GYRO_PROFILES:
            run("probe_upper_gyro_half", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--upper-mu-lag-focus", "--endpoint-lag-rehearsal",
                "--upper-gyro-lag-focus", "--upper-gyro-lag-half-focus",
                "--output", str(output / "probe_upper_gyro_half.json"),
            ])
            off, on = (output / name for name in (
                "probe_endpoint_lag_rehearsal.json", "probe_upper_gyro_half.json"))
            manifest["upper_gyro_half_probe_comparison"] = {
                **compare_upper_gyro_probes(json.loads(off.read_text()),
                                          json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            save()
        if args.profile == "three_quarter_gyro_small_step":
            run("probe_upper_gyro_three_quarter", [
                sys.executable, "-u", "-m", "tools.probe_robustness",
                "--task", training_task, "--mu-range", "0.65", "1.1",
                "--mu-split", "0.8", "--num-envs", "512", "--nominal-fraction", "0.25",
                "--mu-endpoint-focus", "--upper-mu-lag-focus", "--endpoint-lag-rehearsal",
                "--upper-gyro-lag-focus", "--upper-gyro-lag-three-quarter-focus",
                "--output", str(output / "probe_upper_gyro_three_quarter.json"),
            ])
            off, on = (output / name for name in (
                "probe_endpoint_lag_rehearsal.json", "probe_upper_gyro_three_quarter.json"))
            manifest["upper_gyro_three_quarter_probe_comparison"] = {
                **compare_upper_gyro_probes(json.loads(off.read_text()),
                                          json.loads(on.read_text())),
                "off_sha256": sha(off), "on_sha256": sha(on),
            }
            from tools.lag_focus_checks import compare_half_gyro_replay

            historical = root / "outputs/robust52_half_gyro_small_step_20261026"
            historical = historical / "probe_upper_gyro_half.json"
            assert sha(historical) == (
                "edf05517eb6ee2ab37f45c4c766653636adc48d7b8a74c8d6378983d5f5a469f")
            shutil.copy2(historical, output / "reference52_half_probe.json")
            half_path = output / "probe_upper_gyro_half.json"
            half_report, quarter_report = (json.loads(p.read_text()) for p in (half_path, on))
            changed = [i for i, (a, b) in enumerate(zip(half_report["delay_steps"]["gyro"],
                       quarter_report["delay_steps"]["gyro"], strict=True)) if a != b]
            assert set(changed) <= set(range(323, 512, 8))
            assert all(quarter_report["delay_steps"]["gyro"][i] == 1 for i in changed)
            manifest["historical52_half_probe_replay"] = {
                **compare_half_gyro_replay(json.loads(historical.read_text()), half_report),
                "reference_sha256": sha(historical), "replay_sha256": sha(half_path),
                "new_selected_ids": list(range(323, 512, 8)),
                "actual_gyro_zero_to_one_ids": changed,
            }
            save()
        manifest["status"] = "baseline_evaluation"
        evaluate("before", resume, manifest["cases"][:1])
        if args.profile in (
            "memory_continue",
            "aligned",
            "phase_support",
            "yaw_refine",
            "margin_refine",
            "margin_yaw",
            "low_mu_focus",
            "full_mu_rehearsal",
            "balanced_mu",
            "imu_action_lag_focus",
            "mu_endpoint",
            "upper_mu_lag_focus", "endpoint_lag_rehearsal", "endpoint_lag_small_step",
            *FULL_GYRO_PROFILES, "half_gyro_small_step", "three_quarter_gyro_small_step",
        ):
            previous = next(r for r in parent["results"] if r["name"] == "after_mixed_walk")
            if control_review is not None:
                from tools.control_repeatability import compare_control

                compare_control(
                    manifest["cases"][0],
                    json.loads((output / "before_mixed_walk.json").read_text()),
                    control_reference,
                    control_review,
                )
                manifest["control_consistency"] = "within_explicit_reviewed_repeatability"
                save()
            elif manifest["results"][-1]["passed"] != previous["passed"]:
                raise ValueError(
                    "Paired continuation control did not reproduce the parent pass count"
                )
            if args.profile in ("imu_action_lag_focus", "mu_endpoint", "upper_mu_lag_focus",
                                "endpoint_lag_rehearsal", "endpoint_lag_small_step",
                                *FULL_GYRO_PROFILES, *FRACTIONAL_GYRO_PROFILES):
                from tools.lag_focus_checks import compare_strict_control

                compare_strict_control(
                    manifest["cases"][0],
                    json.loads((output / "before_mixed_walk.json").read_text()),
                    json.loads((args.parent_manifest.parent / "after_mixed_walk.json").read_text()),
                )
                manifest["control_consistency"] = "strict_same_count_failures_and_actual_domain"
                save()
        manifest["status"] = "training"
        run(
            "train",
            [
                sys.executable,
                "-u",
                "-m",
                "tools.train_iteration",
                "--task",
                training_task,
                "--name",
                args.name,
                "--iterations",
                str(args.iterations),
                "--num-envs",
                str(args.num_envs),
                "--eval-num-envs",
                str(auxiliary_evaluation_size(args.profile)),
                "--seed",
                str(training_seed),
                "--checkpoint",
                str(training_resume),
                *[arg for item in [*setup, *noise] for arg in ("--override", item)],
            ],
        )
        inner_path = frozen / "outputs/iterations" / args.name / "manifest.json"
        inner = json.loads(inner_path.read_text())
        checkpoint = Path(inner["checkpoint"])
        if learning_rate_derivation is not None or args.profile in UNCHANGED_SMALL_STEP_PROFILES:
            trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert all(g["lr"] == 1.5e-5
                       for g in trained["optimizer_state_dict"]["param_groups"])
            manifest["final_optimizer_lr_verified"] = 1.5e-5
        manifest.update(
            status="evaluating", candidate=str(checkpoint), candidate_sha256=sha(checkpoint)
        )
        # Same mixed control before/after; nominal checks and fresh line starts are not training.
        evaluate("after", checkpoint, manifest["cases"])
        # Freeze code inventory through all subprocesses, including evaluation.
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
