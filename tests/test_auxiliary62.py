"""Pure fixed-cohort checks, no simulator or historical report mutation."""

import copy
from pathlib import Path

import pytest
from tools import compare_auxiliary62 as aux
from tools.refine_payload import policy_noise_overrides
from tools.train_robustness import training_setup


def case(version):
    _, setup = training_setup(aux.PROFILES[version], Path("payload.usd"))
    return dict(
        name="auxiliary_training_domain",
        task=aux.TASKS[version],
        num_envs=512,
        seconds=30,
        seed=218,
        overrides=[x for x in [*setup, *policy_noise_overrides(2)] if x.startswith("env.")],
    )


@pytest.mark.parametrize("version", ["62a", "62b"])
def test_exact_terminal_case_and_no_mutation(version):
    c = case(version)
    original = copy.deepcopy(c)
    aux.verify_new_case(c, version)
    assert c == original


@pytest.mark.parametrize(
    "key,value", [("seed", 217), ("num_envs", 511), ("seconds", 29), ("task", "wrong")]
)
@pytest.mark.parametrize("version", ["62a", "62b"])
def test_changed_case_rejected(version, key, value):
    c = case(version)
    c[key] = value
    with pytest.raises(ValueError):
        aux.verify_new_case(c, version)


@pytest.mark.parametrize("mutation", ["drop", "duplicate", "physical_change"])
def test_override_integrity(mutation):
    c = case("62b")
    if mutation == "drop":
        c["overrides"].pop()
    elif mutation == "duplicate":
        c["overrides"].append(
            next(x for x in c["overrides"] if x.startswith("env.scene.robot.spawn.usd_path="))
        )
    else:
        c["overrides"].append("env.rewards.soft_landing.weight=0")
    with pytest.raises(ValueError):
        aux.verify_new_case(c, "62b")


def reports():
    return {
        v: dict(
            survivors=512,
            initial_domain={"mu": [0.65] * 512},
            per_environment=[dict(index=i, stage_failures=[]) for i in range(512)],
        )
        for v in ("61", "62a", "62b")
    }


@pytest.mark.parametrize("seed", [214, 215, 216, 217, 218])
def test_retains_all512_and_new_failures(seed):
    r = reports()
    r["62b"]["per_environment"][214]["stage_failures"] = ["yaw_rate_rmse"]
    old = copy.deepcopy(r)
    out = aux.compare_records(seed, r)
    assert r == old and out["attempts"] == 512 and len(out["pairs"]) == 512
    assert out["passed"] == {"61": 512, "62a": 512, "62b": 511}
    assert out["pairs"][214]["62b"]["stage_failures"] == ["yaw_rate_rmse"]
    assert out["reward_only_task_bridge_for62b"] == (seed == 218)
    assert not out["accepted"] and not out["exact_full_future_state_rng_claimed"]


@pytest.mark.parametrize(
    "mutation", ["subset", "reorder", "domain", "missing_policy", "unknown_seed"]
)
def test_incomplete_or_unpaired_rejected(mutation):
    r = reports()
    seed = 218
    if mutation == "subset":
        r["62b"]["per_environment"].pop()
    elif mutation == "reorder":
        r["62a"]["per_environment"].reverse()
    elif mutation == "domain":
        r["62b"]["initial_domain"]["mu"][3] = 0.9
    elif mutation == "missing_policy":
        del r["61"]
    else:
        seed = 3600
    with pytest.raises(ValueError):
        aux.compare_records(seed, r)
