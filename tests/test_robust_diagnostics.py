from pathlib import Path

from tools.diagnose_robustness import diagnostic_plan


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
