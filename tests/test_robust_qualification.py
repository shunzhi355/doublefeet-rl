import copy
import importlib.util
from pathlib import Path

import pytest
from tools.qualify_robustness import assess, claim_holdout, holdout_plan, validate_selection
from tools.train_payload import sha


def test_frozen_plan_has_unique_reserved_seeds_and_full_previous_scope():
    cases = holdout_plan(Path("payload.usd"))
    assert sum(c["num_envs"] for c in cases) == 416
    assert len({c["seed"] for c in cases}) == len(cases)
    assert all(3500 <= c["seed"] < 3600 for c in cases)
    nominal = [c for c in cases if c["task"] == "DoubleFeet-LineFollow-v2"]
    assert sum(c["num_envs"] for c in nominal) == 104
    assert sum(c["seconds"] == 600 for c in cases) == 2
    for c in cases:
        keys = [s.split("=", 1)[0] for s in c["overrides"]]
        assert len(keys) == len(set(keys))
        if "LineFollow" in c["task"]:
            assert not any("ranges.lin_vel_x" in s for s in c["overrides"])
    low = next(c for c in cases if c["name"] == "friction_low_line")
    assert (
        "env.events.physics_material.params.static_friction_range=[0.65,0.65]" in low["overrides"]
    )


def test_failed_development_cannot_consume_holdout(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"test fixture")
    manifest = {
        "status": "awaiting_analysis",
        "candidate_sha256": sha(checkpoint),
        "results": [
            {"name": "after_" + name, "passed": 8, "attempts": 8}
            for name in ("mixed_walk", "nominal_walk", "mixed_line", "nominal_line")
        ],
    }
    validate_selection(manifest, checkpoint)
    failed = copy.deepcopy(manifest)
    failed["results"][0]["passed"] = 7
    with pytest.raises(ValueError, match="before all development"):
        validate_selection(failed, checkpoint)
    manifest["candidate_sha256"] = "wrong"
    with pytest.raises(ValueError, match="candidate bytes"):
        validate_selection(manifest, checkpoint)


def test_holdout_seed_block_cannot_be_silently_reused(tmp_path):
    (tmp_path / "outputs").mkdir()
    claim = claim_holdout(tmp_path, "selected_first", "hash")
    before = claim.read_bytes()
    with pytest.raises(FileExistsError):
        claim_holdout(tmp_path, "selected_second", "differenthash")
    assert claim.read_bytes() == before


def test_reviewed3600_plan_changes_only_seeds_and_has_a_separate_single_use_claim(tmp_path):
    import json

    usd = Path("payload.usd")
    old = holdout_plan(usd, memory=True)
    new = holdout_plan(usd, memory=True, seed_block=3600)
    assert len(new) == len(old) == 38
    assert sum(c["num_envs"] for c in new) == 416
    assert all(3600 <= c["seed"] <= 3699 for c in new)
    for before, after in zip(old, new, strict=True):
        assert after == before | {"seed": before["seed"] + 100}
    (tmp_path / "outputs").mkdir()
    first = claim_holdout(tmp_path, "round50", "old")
    saved = first.read_bytes()
    second = claim_holdout(tmp_path, "future_selection", "new", 3600)
    assert first.read_bytes() == saved
    assert json.loads(second.read_text())["reserved_block"] == [3600, 3699]
    with pytest.raises(FileExistsError):
        claim_holdout(tmp_path, "later_selection", "different", 3600)
    for bad in (True, 3600., 3650, 3700):
        with pytest.raises(ValueError):
            holdout_plan(usd, seed_block=bad)
        with pytest.raises(ValueError):
            claim_holdout(tmp_path, "wrong", "hash", bad)


def test_long_run_does_not_count_only_one_lap():
    case = next(c for c in holdout_plan(Path("payload.usd")) if c["name"] == "mixed_long")
    report = {
        "task": case["task"],
        "seed": case["seed"],
        "checkpoint": "model.pt",
        "num_envs": 8,
        "requested_seconds": 600,
        "observations_corruption": True,
        "policy_deterministic": True,
        "overrides": case["overrides"],
        "first_episode_seconds": [600.0] * 8,
        "first_episode_failures": [[] for _ in range(8)],
        "full_laps": [4] * 7 + [1],
        "per_environment": [{"index": i, "line_failures": []} for i in range(8)],
    }
    assert assess(case, report, Path("model.pt"))["passed"] == 7
    report["first_episode_seconds"][0] = 590
    assert assess(case, report, Path("model.pt"))["passed"] == 6
    report["full_laps"][0] = float("nan")
    with pytest.raises(ValueError, match="lap counts"):
        assess(case, report, Path("model.pt"))


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_all_holdout_configs_resolve_without_running_reserved_seeds():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    for case in holdout_plan(Path("outputs/robust_inputs/base_plus1kg.usd")):
        cfg, _ = resolve_task_config(
            case["task"],
            "rsl_rl_cfg_entry_point",
            overrides=["physics=newton_mjwarp", *case["overrides"]],
        )
        cfg.validate()
        assert cfg.copy().actions.joint_pos.max_target_rate == 2.0
        assert tuple(cfg.commands.gait.clearance_m) == (0.006, 0.006)
