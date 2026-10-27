import copy
from pathlib import Path

import pytest
from tools.trace_auxiliary61 import JOBS, SEEDS, historical_fields_differing, trace_case


def original(seed=217):
    return dict(name="auxiliary_training_domain", num_envs=512, seconds=30, seed=seed,
                task="DoubleFeet-SupportYawMemoryWalk-v7",
                overrides=["env.scene.robot.spawn.usd_path=old.usd", "env.nominal_fraction=0.25"])


@pytest.mark.parametrize("seed", SEEDS)
def test_all_complete_cohorts_only_relocate_payload(seed):
    c = original(seed)
    before = copy.deepcopy(c)
    result = trace_case(c, Path("new.usd"))
    assert c == before
    assert result == before | {"overrides": ["env.scene.robot.spawn.usd_path=new.usd",
                                             "env.nominal_fraction=0.25"]}


@pytest.mark.parametrize("key,value", [("num_envs", 16), ("num_envs", 511), ("seconds", 29),
                                       ("seed", 3600), ("seed", 118), ("task", "v9")])
def test_refuse_subsets_or_changed_case(key, value):
    c = original() | {key: value}
    with pytest.raises(ValueError):
        trace_case(c, Path("new.usd"))


@pytest.mark.parametrize("mode", ["missing", "duplicate"])
def test_asset_identity_required(mode):
    c = original()
    c["overrides"] = c["overrides"][1:] if mode == "missing" else c["overrides"] * 2
    with pytest.raises(ValueError):
        trace_case(c, Path("new.usd"))


def test_fixed_all4096_plan_not_failed_subset():
    assert JOBS == tuple((str(v), s) for s in (217, 216, 215, 214) for v in (61, 59))
    assert len(JOBS) * 512 == 4096


def test_report_changes_retained_not_waived():
    old = dict(checkpoint="old", overrides=original()["overrides"], survivors=512,
               per_environment=[dict(index=0, stage_failures=["yaw_rate_rmse_rad_s"])])
    fresh = copy.deepcopy(old)
    fresh.update(checkpoint="new", initial_state_audit={}, motion_trace={})
    fresh["overrides"][0] = "env.scene.robot.spawn.usd_path=new.usd"
    assert historical_fields_differing(old, fresh) == []
    fresh["per_environment"][0]["stage_failures"] = []
    assert historical_fields_differing(old, fresh) == ["per_environment"]
    assert old["per_environment"][0]["stage_failures"]


@pytest.mark.skipif(not Path("outputs/aux61_three_seed_controls_20261027/manifest.json").exists(),
                    reason="Immutable workstation auxiliary61 evidence required")
def test_all2048_historical_pairs_revalidated():
    from tools.trace_auxiliary61 import references

    m, models, reports, cases, paths = references(Path.cwd(), require_current_source=False)
    assert m["status"] == "awaiting_analysis"
    assert set(models) == {"59", "61"} and len(reports) == 8
    assert set(cases) == set(SEEDS) and len(paths) == 12
    assert sum(len(r["per_environment"]) for r in reports.values()) == 4096
