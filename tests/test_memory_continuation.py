import json
import sys

import pytest
import torch
from test_command_scaling import checkpoint_fixture
from tools import train_robustness
from tools.refresh_training_state import refresh
from tools.train_payload import sha

from doublefeet_rl.action_memory import expand_checkpoint


@pytest.mark.parametrize(
    "profile", ["memory_continue", "aligned", "phase_support", "yaw_refine", "margin_refine",
                "margin_yaw", "low_mu_focus", "full_mu_rehearsal", "balanced_mu",
                "imu_action_lag_focus", "mu_endpoint", "upper_mu_lag_focus",
                "endpoint_lag_rehearsal", "endpoint_lag_small_step",
                "upper_gyro_small_step", "half_gyro_small_step"]
)
def test_continuation_requires_finished_original_reports_and_preserves_checkpoint(
    tmp_path, monkeypatch, profile
):
    checkpoint = tmp_path / "model.pt"
    model, _ = expand_checkpoint(refresh(checkpoint_fixture()))
    model["actor_state_dict"]["mlp.0.weight"][:, 220:] = 0.01  # genuinely trained new columns
    if profile in train_robustness.UNCHANGED_SMALL_STEP_PROFILES:
        for group in model["optimizer_state_dict"]["param_groups"]:
            group["lr"] = 1.5e-5
    torch.save(model, checkpoint)
    digest = sha(checkpoint)
    manifest_path = tmp_path / "manifest.json"
    parent = {
        "status": "awaiting_analysis",
        "observation_contract": "v5_requested_action_memory_270",
        "candidate": str(checkpoint),
        "candidate_sha256": digest,
        "cases": [],
        "results": [],
    }
    for name in ("mixed_walk", "nominal_walk", "mixed_line", "nominal_line"):
        task = (
            "DoubleFeet-MemoryLineFollow-v5"
            if name.endswith("line")
            else "DoubleFeet-MemoryCommandWalk-v5"
        )
        case = {"name": name, "task": task, "num_envs": 1, "seconds": 30}
        parent["cases"].append(case)
        report = {
            "checkpoint": str(checkpoint),
            "task": task,
            "first_episode_seconds": [30],
            "first_episode_failures": [[]],
            "per_environment": [
                {
                    "index": 0,
                    "stage_failures": ["swing_clear_fraction"],
                    "line_failures": ["swing_clear_fraction"],
                }
            ],
        }
        path = tmp_path / ("after_" + name + ".json")
        path.write_text(json.dumps(report))
        parent["results"].append(
            {"name": "after_" + name, "passed": 0, "attempts": 1, "report_sha256": sha(path)}
        )
    manifest_path.write_text(json.dumps(parent))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_robustness",
            "--name",
            "unit_never_runs",
            "--profile",
            profile,
            "--checkpoint",
            str(checkpoint),
            "--checkpoint-sha256",
            digest,
            "--parent-manifest",
            str(manifest_path),
            "--num-envs", "512", "--iterations", "600",
        ],
    )

    def stop_before_any_worktree_access(*args, **kwargs):
        raise RuntimeError("validated_before_freezing")

    monkeypatch.setattr(
        train_robustness.subprocess, "check_output", stop_before_any_worktree_access
    )
    with pytest.raises(RuntimeError, match="validated_before_freezing"):
        train_robustness.main()
    assert sha(checkpoint) == digest  # optimizer and learned memory weights are not reset
    parent["status"] = "evaluating"
    manifest_path.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match="four-case"):
        train_robustness.main()
    parent["status"] = "awaiting_analysis"
    parent["cases"] = parent["cases"][:2]
    manifest_path.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match="four-case"):
        train_robustness.main()
    parent["cases"] += [{"name": name} for name in ("mixed_line", "nominal_line")]
    manifest_path.write_text(json.dumps(parent))
    (tmp_path / "after_mixed_walk.json").write_text("tampered")
    with pytest.raises(ValueError, match="report has changed"):
        train_robustness.main()
