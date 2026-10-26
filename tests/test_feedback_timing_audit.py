import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from tools.audit_feedback_timing import compare_initial, timing_plan
from tools.qualify_robustness import holdout_plan


def test_fixed_exposed_plan_changes_only_named_delays_not_physics_or_old_holdout():
    usd = Path("payload.usd")
    originals = holdout_plan(usd, memory=True)
    before = copy.deepcopy(originals)
    rng = torch.get_rng_state()
    plan = timing_plan(usd)
    assert torch.equal(rng, torch.get_rng_state())
    assert originals == before == holdout_plan(usd, memory=True)
    assert len(plan) == len({c["name"] for c in plan}) == 12
    assert sum(c["num_envs"] for c in plan) == 96
    assert {c["seed"] for c in plan} == {3572, 3578}
    for case in plan:
        base = next(c for c in originals if c["name"] == case["parent_case"])
        assert case["seconds"] == 30 and case["minimum_laps"] == 0
        assert case["num_envs"] == 8 and case["task"] == base["task"]
        expected = dict(s.split("=", 1) for s in base["overrides"])
        for term, delay in case["changed_delays"].items():
            expected[f"env.observations.policy.{term}.params.delay_steps"] = f"[{delay},{delay}]"
        assert case["overrides"] == [k + "=" + v for k, v in expected.items()]
    assert [c["changed_delays"] for c in plan[:6]] == [
        {}, {"base_ang_vel": 0}, {"joint_pos": 0, "joint_vel": 0},
        {"joint_pos": 0, "joint_vel": 1}, {"joint_pos": 1, "joint_vel": 0},
        {"joint_pos": 1, "joint_vel": 1},
    ]


def sample():
    return {"initial_state_audit": {
        "domain": {"mu": [.9] * 8, "measurement_delay_steps": {
            name: [1] * 8 for name in
            ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")}},
        "state": {"joint_pos": [[0.] * 10 for _ in range(8)]},
        "observation": {"full_actor": [[.1] * 270 for _ in range(8)]},
        "torch_rng_sha256": {"cpu": "a", "cuda": "b"},
        "snapshot_read_only_verified": True,
    }}


def test_pairing_detects_domain_state_actor_rng_and_unintended_delay_differences():
    control, variant = sample(), sample()
    variant["initial_state_audit"]["domain"]["measurement_delay_steps"]["base_ang_vel"] = [0] * 8
    saved = copy.deepcopy((control, variant))
    assert all(compare_initial(control, variant, {"base_ang_vel": 0}).values())
    assert (control, variant) == saved
    assert not all(compare_initial(control, variant, {}).values())
    for key in ("domain", "state", "observation", "torch_rng_sha256"):
        changed = copy.deepcopy(variant)
        changed["initial_state_audit"][key]["unexpected"] = 1
        assert not all(compare_initial(control, changed, {"base_ang_vel": 0}).values())
    variant["initial_state_audit"]["snapshot_read_only_verified"] = False
    assert not compare_initial(control, variant, {"base_ang_vel": 0})["snapshots_read_only"]
    with pytest.raises(ValueError, match="Missing"):
        compare_initial({}, {}, {})
    with pytest.raises(ValueError, match="Unsupported"):
        compare_initial(control, control, {"projected_gravity": 0})


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_native_configs_keep_original_physics_and_only_change_named_feedback():
    from isaaclab_tasks.utils import resolve_task_config

    import doublefeet_rl.tasks  # noqa: F401

    for case in timing_plan(Path("outputs/robust_inputs/base_plus1kg.usd")):
        cfg, _ = resolve_task_config(case["task"], "rsl_rl_cfg_entry_point",
                                    overrides=["physics=newton_mjwarp", *case["overrides"]])
        cfg.validate()
        assert cfg.actions.joint_pos.max_target_rate == 2.0
        assert tuple(cfg.commands.gait.clearance_m) == (.006, .006)
        for term, delay in case["changed_delays"].items():
            actual = getattr(cfg.observations.policy, term).params["delay_steps"]
            assert tuple(actual) == (delay, delay)
