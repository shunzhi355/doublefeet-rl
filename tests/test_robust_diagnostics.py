from pathlib import Path

import pytest
from tools.diagnose_robustness import (
    diagnostic_plan,
    evaluation_command,
    turning_plan,
    validate_report,
)


def test_development_ablations_change_only_named_factors_and_keep_gates():
    plan = diagnostic_plan(Path("/checked/base_plus1kg.usd"))
    assert len(plan) == 11
    assert {case["seed"] for case in plan} == {3331}
    settings = {case["name"]: dict(item.split("=", 1) for item in case["overrides"])
                for case in plan}
    nominal = settings["nominalized"]
    for case in plan:
        assert len(case["overrides"]) == len(settings[case["name"]])
        assert case["seconds"] == 30 and case["num_envs"] == 16
        assert settings[case["name"]]["env.rewards.yaw_error.weight"] == "-2.5"
    for name in ("friction_low", "friction_high", "mass_low", "mass_high", "action_lag_20ms"):
        assert sum(value != nominal[key] for key, value in settings[name].items()) == 1
    assert settings["push_xy"]["env.events.push_robot.params.x"] == "0.03"
    assert settings["sensor_lag_20ms"]["env.actions.joint_pos.delay_steps"] == "[0,0]"


def test_optional_turns_do_not_change_existing_factor_or_holdout_plans():
    from tools.qualify_robustness import holdout_plan

    usd = Path("payload.usd")
    before = diagnostic_plan(usd)
    turns = turning_plan(usd)
    assert diagnostic_plan(usd) == before and len(before) == 11
    assert [c["seed"] for c in turns] == [3349, 3350]
    for case, yaw in zip(turns, (0.08, -0.08), strict=True):
        assert case["task"] == "DoubleFeet-CommandWalk-v2"
        values = dict(item.split("=", 1) for item in case["overrides"])
        assert values["env.commands.base_velocity.ranges.ang_vel_z"] == f"[{yaw}, {yaw}]"
        assert case["seconds"] == 30 and case["num_envs"] == 16
    holdout = holdout_plan(usd)
    assert sum(c["num_envs"] for c in holdout) == 416
    assert all(3500 <= c["seed"] <= 3599 for c in holdout)


def test_command_uses_actual_case_and_report_provenance_is_checked():
    case = turning_plan(Path("payload.usd"))[1]
    checkpoint, output = Path("candidate.pt"), Path("report.json")
    command = evaluation_command("python", case, checkpoint, output)
    assert command[command.index("--seed") + 1] == "3350"
    assert command[command.index("--seconds") + 1] == "30"
    assert command[command.index("--num-envs") + 1] == "16"
    report = dict(task=case["task"], checkpoint=str(checkpoint), seed=case["seed"],
                  requested_seconds=case["seconds"], num_envs=case["num_envs"],
                  overrides=case["overrides"], observations_corruption=True,
                  policy_deterministic=True)
    validate_report(case, report, checkpoint)
    for key, bad in (("seed", 3331), ("task", "wrong"), ("num_envs", 8),
                     ("requested_seconds", 10), ("checkpoint", "wrong.pt"),
                     ("observations_corruption", False), ("policy_deterministic", False),
                     ("overrides", [])):
        with pytest.raises(ValueError, match="recorded case"):
            validate_report(case, report | {key: bad}, checkpoint)
