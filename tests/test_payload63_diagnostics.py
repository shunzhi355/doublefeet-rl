"""A fixed descriptive contrast, not another model/seed/gate selection sweep."""

from pathlib import Path

from tools.diagnose_payload63 import diagnostic_cases
from tools.preflight_payload64_mass import mass_cases


def test_fixed_four_by_four_nominal_matrix_and_all_original_durations():
    cases = diagnostic_cases(Path("/tmp/estimates"))
    assert len(cases) == 16 and sum(c["num_envs"] for c in cases) == 128
    assert len({c["name"] for c in cases}) == 16
    assert {c["seed"] for c in cases} == {2011, 3347, 3349, 3350}
    for case in cases:
        line = case["condition"] == "line"
        assert case["seconds"] == (150 if line else 30)
        assert case["minimum_laps"] == int(line)
        assert "Robust" not in case["task"]
        assert not any(
            "noise.n_" in value or "payload_mass" in value for value in case["overrides"]
        )


def test_each_contrast_changes_only_asset_path_not_control_or_gates():
    cases = diagnostic_cases(Path("/tmp/estimates"))
    for condition in {c["condition"] for c in cases}:
        rows = [c for c in cases if c["condition"] == condition]
        stripped = [
            [x for x in c["overrides"] if not x.startswith("env.scene.robot.spawn.usd_path=")]
            for c in rows
        ]
        assert all(value == stripped[0] for value in stripped)
        assert (
            len(
                {
                    next(
                        x for x in c["overrides"] if x.startswith("env.scene.robot.spawn.usd_path=")
                    )
                    for c in rows
                }
            )
            == 4
        )
        for key in ("task", "seconds", "seed", "num_envs", "minimum_laps"):
            assert len({c[key] for c in rows}) == 1


def test_mixed_plan_fixed_168_starts_existing_domains_only():
    cases = diagnostic_cases(Path("/tmp/estimates"), mixed=True)
    assert len(cases) == 12 and sum(c["num_envs"] for c in cases) == 168
    assert len({c["name"] for c in cases}) == 12
    assert {c["distribution"] for c in cases} == {
        "original_point",
        "centered_half_box",
        "centered_full_box",
    }
    for condition, seed in (
        ("straight", 3301),
        ("positive_turn", 3349),
        ("negative_turn", 3350),
        ("line", 3311),
    ):
        rows = [c for c in cases if c["condition"] == condition]
        assert len(rows) == 3
        assert all(c["seed"] == seed for c in rows)
        assert all(c["num_envs"] == (8 if condition == "line" else 16) for c in rows)
        assert all(c["seconds"] == (150 if condition == "line" else 30) for c in rows)
        assert all("Robust" in c["task"] for c in rows)
        stripped = [
            [v for v in c["overrides"] if not v.startswith("env.scene.robot.spawn.usd_path=")]
            for c in rows
        ]
        assert all(values == stripped[0] for values in stripped)
        assert not any("events." in v for v in stripped[0])
        assert any("noise.n_" in v for v in stripped[0])


def test_mass_endpoint_plan_exact_four_no_new_domain_range():
    cases = mass_cases()
    assert len(cases) == len({c["name"] for c in cases}) == 4
    assert {c["mass_delta_kg"] for c in cases} == {-0.1, 0.1}
    assert {c["distribution"] for c in cases} == {"centered_half_box", "centered_full_box"}
