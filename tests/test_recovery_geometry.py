import importlib.util

import numpy as np
import pytest
from tools.recovery_geometry import templates


def test_fallen_templates_are_ground_clear_and_within_urdf_envelope():
    report = templates()
    assert len(report["templates"]) == 76
    assert len(report["joint_limits"]) == 10
    assert not report["recovery_qualified"]
    assert report["payload_collision_not_modelled"]
    for row in report["templates"]:
        assert np.isclose(np.linalg.norm(row["quat_xyzw"]), 1)
        assert np.isclose(row["minimum_collision_z_m"], .003)
        assert row["root_z_m"] > 0
    for row in report["joint_limits"].values():
        assert row["lower"] < 0 < row["upper"]
        assert row["effort"] <= 1.667131
        assert row["velocity"] <= 5.235989


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_recovery_config_preserves_physical_limits_and_uses_distinct_action_contract():
    from doublefeet_rl.tasks.recovery_env_cfg import DoubleFeetRecoveryEnvCfg

    cfg = DoubleFeetRecoveryEnvCfg()
    cfg.validate()
    scales = cfg.actions.joint_pos.scale
    for name, limits in templates()["joint_limits"].items():
        assert scales[name] <= .95 * limits["upper"] + 1e-9
        assert -scales[name] >= .95 * limits["lower"] - 1e-9
    assert cfg.actions.joint_pos.max_target_rate == 2
    assert cfg.actions.joint_pos.time_constant == .05
    assert cfg.events.push_robot is None
    assert cfg.rewards.stable.weight == 5
    cfg.events.reset_base.params["easy_probability"] = 0
    assert cfg.copy().events.reset_base.params["easy_probability"] == 0
