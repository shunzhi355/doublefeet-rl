from pathlib import Path

import pytest
from tools.diagnose_robustness import (
    diagnostic_plan,
    evaluation_command,
    exposed_mixed_line_plan,
    feedback_delay_plan,
    interaction_plan,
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


def test_interaction_plan_is_fixed_existing_physics_contrast_without_holdout_reuse():
    import itertools

    from tools.refine_payload import policy_noise_overrides

    usd = Path("payload.usd")
    original = diagnostic_plan(usd)
    plan = interaction_plan(usd)
    assert len(plan) == len({case["name"] for case in plan}) == 8
    assert diagnostic_plan(usd) == original
    assert {case["seed"] for case in plan} == {3361}
    assert sum(case["num_envs"] for case in plan) == 128
    noise = dict(item.split("=", 1) for item in policy_noise_overrides(2))
    for case, (friction, delay, varied) in zip(
        plan, itertools.product((1.0, 0.65), (0, 1), (False, True)), strict=True
    ):
        values = dict(item.split("=", 1) for item in case["overrides"])
        assert len(values) == len(case["overrides"])
        assert case["task"] == "DoubleFeet-RobustWalk-v3" and case["seconds"] == 30
        assert values["env.events.physics_material.params.static_friction_range"] == (
            f"[{friction},{friction}]"
        )
        assert values["env.actions.joint_pos.delay_steps"] == f"[{delay},{delay}]"
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            assert values[f"env.observations.policy.{term}.params.delay_steps"] == (
                f"[{delay},{delay}]"
            )
        assert all(values[key] == value for key, value in noise.items())
        assert values["env.events.payload_mass.params.mass_distribution_params"] == "[0.0,0.0]"
        assert values["env.events.push_robot.params.x"] == "0.0"
        assert values["env.events.push_robot.params.y"] == "0.0"
        for name in ("kp_range", "kd_range"):
            assert values[f"env.events.servo_variation.params.{name}"] == (
                "[0.9,1.1]" if varied else "[1.0,1.0]"
            )
        for name in ("strength_range", "speed_range"):
            assert values[f"env.events.servo_variation.params.{name}"] == (
                "[0.85,1.0]" if varied else "[1.0,1.0]"
            )
        command = evaluation_command("python", case, Path("candidate.pt"), Path("report.json"))
        assert command[command.index("--seed") + 1] == "3361"


def test_feedback_contrast_changes_only_q_qd_delays_from_lowmu_lagged_servo_case():
    from itertools import product

    usd = Path("payload.usd")
    original = interaction_plan(usd)
    base = dict(item.split("=", 1) for item in original[-1]["overrides"])
    plan = feedback_delay_plan(usd)
    assert len(plan) == len({c["name"] for c in plan}) == 4
    assert {c["seed"] for c in plan} == {3371}
    assert sum(c["num_envs"] for c in plan) == 64
    assert interaction_plan(usd) == original
    keys = {"env.observations.policy.joint_pos.params.delay_steps",
            "env.observations.policy.joint_vel.params.delay_steps"}
    for c, (q, qd) in zip(plan, product((0, 1), repeat=2), strict=True):
        values = dict(item.split("=", 1) for item in c["overrides"])
        assert len(c["overrides"]) == len(values) and values.keys() == base.keys()
        assert c["name"] == f"feedback_q{q}_qd{qd}" and c["seconds"] == 30
        assert {key for key in values if values[key] != base[key]} <= keys
        assert values["env.observations.policy.joint_pos.params.delay_steps"] == f"[{q},{q}]"
        assert values["env.observations.policy.joint_vel.params.delay_steps"] == f"[{qd},{qd}]"
        for key in ("env.actions.joint_pos.delay_steps",
                    "env.observations.policy.base_ang_vel.params.delay_steps",
                    "env.observations.policy.projected_gravity.params.delay_steps"):
            assert values[key] == "[1,1]"
        assert values["env.events.physics_material.params.static_friction_range"] == "[0.65,0.65]"
        assert values["env.events.payload_mass.params.mass_distribution_params"] == "[0.0,0.0]"
        assert "env.imu_action_lag_focus" not in values
        command = evaluation_command("python", c, Path("candidate.pt"), Path("report.json"))
        assert command[command.index("--seed") + 1] == "3371"


def test_exposed_regression_keeps_all_original8_cases150seconds_and64starts():
    from tools.qualify_robustness import holdout_plan

    usd = Path("payload.usd")
    original = holdout_plan(usd)
    plan = exposed_mixed_line_plan(usd)
    assert plan == [c for c in original if c["name"].startswith("mixed_line_")]
    assert [c["seed"] for c in plan] == list(range(3571, 3579))
    assert len(plan) == 8 and sum(c["num_envs"] for c in plan) == 64
    assert all(c["seconds"] == 150 and c["minimum_laps"] == 1 for c in plan)
    assert holdout_plan(usd) == original
