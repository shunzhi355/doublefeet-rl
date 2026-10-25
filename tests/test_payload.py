"""Added mass must not silently scale all links or invent a payload inertia."""

import hashlib
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from tools.prepare_payload import ROOT, SOURCE, point_payload_spec, prepare
from tools.train_payload import evaluation_cases, passed_starts, walk_overrides
from tools.validate_stability import OVERRIDES


def test_payload_is_additional_not_replacement_mass():
    robot = ET.parse(ROOT / "src/doublefeet_rl/assets/data/doublefeet/robot.urdf").getroot()
    masses = {p.get("name"): float(p.find("inertial/mass").get("value"))
              for p in robot.findall("link")}
    spec = point_payload_spec(masses["base_link"], sum(masses.values()), 1.0)
    assert spec["original_base_mass_kg"] == pytest.approx(0.297231804589582)
    assert spec["loaded_base_mass_kg"] == pytest.approx(1.297231804589582)
    assert spec["loaded_total_mass_kg"] == pytest.approx(1.8626931772903091)
    assert spec["payload_intrinsic_inertia_kg_m2"] == [0, 0, 0]
    assert not spec["hardware_calibrated"] and not spec["geometry_changed"]


@pytest.mark.parametrize("values", [
    (0, 1, 1), (-1, 1, 1), (1, 0.5, 1), (1, 2, 0), (1, 2, -1),
    (float("nan"), 2, 1), (1, float("inf"), 1), (1, 2, float("nan")),
])
def test_invalid_mass_rejected(values):
    with pytest.raises(ValueError):
        point_payload_spec(*values)


def test_payload_experiment_preserves_controller_and_has_paired_and_holdout_sets():
    usd = Path("/tmp/fixed_payload.usd")
    before, after = evaluation_cases(usd, "before"), evaluation_cases(usd, "after")
    assert len(before) == 4 and len(after) == 9
    assert len({c["name"] for c in before + after}) == 13
    assert {c["seed"] for c in before} == {2001, 2002, 2003, 2011}
    assert {c["seed"] for c in after if c["group"] == "holdout"} == {
        2101, 2102, 2103, 2111, 2112,
    }
    for original in before:
        paired = next(c for c in after if c["seed"] == original["seed"])
        for key in ("task", "seconds", "num_envs", "overrides"):
            assert original[key] == paired[key]
    for case in before + after:
        assert case["overrides"][-1] == "env.scene.robot.spawn.usd_path=" + str(usd)
        if "LineFollow" in case["task"]:
            assert case["overrides"][:-1] == OVERRIDES
            assert case["seconds"] == 150 and case["num_envs"] == 8
        else:
            assert case["seconds"] == 30 and case["num_envs"] == 16
    train = walk_overrides(usd)
    assert "env.commands.gait.frequency_hz=[1.0,1.0]" in train
    assert not any("clearance" in entry or "actuators" in entry for entry in train)
    assert len({entry.split("=", 1)[0] for entry in train}) == len(train)
    with pytest.raises(ValueError):
        evaluation_cases(usd, "invalid")


def test_early_fall_is_zero_passes_but_incomplete_report_is_an_error():
    case = {"num_envs": 2, "seconds": 30, "task": "DoubleFeet-CommandWalk-v2"}
    report = {"first_episode_seconds": [0.4, 0.6],
              "first_episode_failures": [["tilt"], ["too_low"]],
              "survivors": 0, "error": "No survivors beyond first second"}
    assert passed_starts(case, report) == 0
    report["first_episode_failures"][0] = []
    with pytest.raises(ValueError, match="Incomplete"):
        passed_starts(case, report)


def test_per_start_failures_and_full_duration_are_both_required():
    case = {"num_envs": 2, "seconds": 30, "task": "DoubleFeet-CommandWalk-v2"}
    report = {"first_episode_seconds": [30.0, 30.0], "first_episode_failures": [[], []],
              "per_environment": [{"index": 0, "stage_failures": []},
                                  {"index": 1, "stage_failures": []}]}
    assert passed_starts(case, report) == 2
    report["per_environment"][1]["stage_failures"] = ["swing_clear_fraction"]
    assert passed_starts(case, report) == 1
    report["first_episode_seconds"][0] = 29
    assert passed_starts(case, report) == 0
    report["first_episode_seconds"][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        passed_starts(case, report)


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("pxr") is None, reason="USD unavailable")
def test_usd_adds_only_base_mass_and_preserves_source(tmp_path):
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    target = tmp_path / "payload.usd"
    report = prepare(target)
    assert report["source_sha256"] == digest == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert report["payload_center_body_m"] == [0, 0, 0]
    assert len(report["bodies_after"]) == 11
    for name, before in report["bodies_before"].items():
        after = report["bodies_after"][name]
        assert after["mass_kg"] == pytest.approx(before["mass_kg"] + (name == "base_link"))
        for key in ("com_m", "diagonal_inertia_kg_m2", "principal_axes_xyzw"):
            assert after[key] == before[key]
    assert Path(report["payload_usd"]) == target
    with pytest.raises(ValueError, match="overwrite"):
        prepare(target)
    with pytest.raises(ValueError, match="overwrite"):
        prepare(SOURCE)
