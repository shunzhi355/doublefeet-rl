"""A fixed descriptive contrast, not another model/seed/gate selection sweep."""

from pathlib import Path

from tools.diagnose_payload63 import diagnostic_cases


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
