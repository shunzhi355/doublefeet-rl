import importlib.util

import pytest
import torch

from doublefeet_rl.robustness import (
    StepDelay,
    impulse_metrics,
    material_shape_groups,
    nominal_cohort,
)


def test_nominal_anchor_is_opt_in_and_bounded():
    assert not nominal_cohort(256, 0.0, "cpu").any()
    assert nominal_cohort(256, 0.25, "cpu").sum() == 64
    for bad in (True, -0.1, 0.6, float("nan")):
        with pytest.raises(ValueError):
            nominal_cohort(8, bad, "cpu")


def test_material_selection_handles_interleaved_static_shapes():
    labels = [
        "/World/envs/env_0/Robot/base",
        "/World/envs/env_0/Track/BoardCollider",
        "/World/envs/env_0/Robot/left_foot",
        "/World/envs/env_0/Track/CenterLine",
        "/World/envs/env_1/Robot/base",
        "/World/envs/env_1/Track/BoardCollider",
        "/World/envs/env_1/Robot/left_foot",
    ]
    robots, floors = material_shape_groups(labels, 2)
    assert robots == [[0, 2], [4, 6]] and floors == [1, 5]
    with pytest.raises(ValueError):
        material_shape_groups(labels[:-1], 2)


def test_delay_first_frame_repeat_duplicates_and_partial_reset():
    b = StepDelay(2, 1, (1, 1), "cpu")
    assert b.update(torch.tensor([[1.0], [2.0]]), 0).tolist() == [[1.0], [2.0]]
    assert b.update(torch.tensor([[3.0], [4.0]]), 1).tolist() == [[1.0], [2.0]]
    assert b.update(torch.tensor([[9.0], [9.0]]), 1).tolist() == [[1.0], [2.0]]
    b.reset([1])
    assert b.update(torch.tensor([[5.0], [6.0]]), 2).tolist() == [[3.0], [6.0]]
    assert b.update(torch.tensor([[7.0], [8.0]]), 3).tolist() == [[5.0], [6.0]]


def test_zero_delay_and_bad_ranges():
    b = StepDelay(2, 3, (0, 0), "cpu")
    for step in range(3):
        value = torch.rand(2, 3)
        assert torch.equal(b.update(value, step), value)
    for bounds in ((-1, 1), (0, 3), (2, 1), (0, 1.0)):
        with pytest.raises(ValueError):
            StepDelay(2, 3, bounds, "cpu")


def test_impulse_metrics_does_not_hide_failure_or_censoring():
    count = torch.ones(200, 2)
    zeros = torch.zeros(200, 2)
    active = torch.ones(200, 2, dtype=torch.bool)
    active[10:, 1] = False
    result = impulse_metrics(count, torch.zeros(200, 2, 6), zeros, zeros, zeros, active, 0.02)
    assert result[0]["impulses"][0]["settling_completion_s"] == 0.5
    assert result[0]["impulses"][0]["full_window_observed"]
    assert result[1]["impulses"][0]["settling_completion_s"] is None
    assert result[1]["impulses"][0]["failed_or_censored"]
    assert not result[0]["impulses"][0]["nonzero_impulse"]


def test_impulse_summaries_keep_preexisting_motion_and_noop_visible():
    count = torch.zeros(400, 1)
    count[200:] = 1
    tilt = torch.full((400, 1), 0.2)
    error = torch.full_like(tilt, 0.01)
    active = torch.ones(400, 1, dtype=torch.bool)
    delta = torch.zeros(400, 1, 6)
    delta[200:, 0, 0] = 0.02
    row = impulse_metrics(count, delta, tilt, error, error, active, 0.02)[0]["impulses"][0]
    assert row["nonzero_impulse"] and row["pre3s_complete_without_other_impulse"]
    assert row["pre3s_summary"]["samples"] == 150
    assert row["post_first1s_summary"]["samples"] == 50
    assert row["pre3s_summary"]["tilt_max_deg"] == row["post_last1s_summary"]["tilt_max_deg"]
    assert row["settling_completion_s"] is None  # Legacy absolute criterion is not loosened.


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Needs native stack")
def test_robust_config_copy_and_nominal_preservation():
    from doublefeet_rl.tasks.command_env_cfg import DoubleFeetCommandWalkEnvCfg
    from doublefeet_rl.tasks.robust_env_cfg import (
        DoubleFeetRobustLineEnvCfg,
        DoubleFeetRobustWalkEnvCfg,
    )

    for cls in (DoubleFeetRobustWalkEnvCfg, DoubleFeetRobustLineEnvCfg):
        cfg = cls()
        cfg.validate()
        assert cfg.events.payload_mass.params["recompute_inertia"] is False
        assert cfg.actions.joint_pos.max_target_rate == 2
        assert cfg.actions.joint_pos.time_constant == 0.05
        assert cfg.observations.policy.history_length == 5
        assert cfg.observations.policy.joint_vel.scale == 0.05
        assert cfg.nominal_fraction == 0
        cfg.nominal_fraction = 0.25
        cfg.events.push_robot.params["x"] = 0.01
        cfg.actions.joint_pos.delay_steps = (0, 0)
        clone = cfg.copy()
        assert clone.events.push_robot.params["x"] == 0.01
        assert clone.actions.joint_pos.delay_steps == (0, 0)
        assert clone.nominal_fraction == 0.25
    nominal = DoubleFeetCommandWalkEnvCfg()
    assert nominal.events.push_robot is None
    assert not hasattr(nominal.actions.joint_pos, "delay_steps")
