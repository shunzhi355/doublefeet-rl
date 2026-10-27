import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
from tools.analyze_motion57 import support_energy
from tools.qualify_robustness import holdout_plan
from tools.trace_motion57 import (
    DESIGN,
    JOBS,
    MODELS,
    PROOFS,
    REFERENCES,
    main,
    trace_case,
    verify_receipt,
)


def case(name="mixed_line_4"):
    return next(c for c in holdout_plan(Path("old.usd"), memory=True) if c["name"] == name)


def test_fixed_two_models_two_full_cases_no_new_seeds():
    assert JOBS == (("57", "mixed_line_4"), ("56", "mixed_line_4"),
                    ("57", "mixed_line_7"), ("56", "mixed_line_7"))
    assert set(MODELS) == {"56", "57"} and len(REFERENCES) == 2
    assert DESIGN == "post_eval_buffers_motion57"


@pytest.mark.parametrize("name", ["mixed_line_4", "mixed_line_7"])
def test_only_asset_relocated_without_mutating_original(name):
    old = case(name)
    snapshot = copy.deepcopy(old)
    new = trace_case(old, Path("new.usd"))
    assert old == snapshot
    assert old.keys() == new.keys()
    for key in old:
        if key != "overrides":
            assert old[key] == new[key]
    assert [(a, b) for a, b in zip(old["overrides"], new["overrides"], strict=True)
            if a != b] == [("env.scene.robot.spawn.usd_path=old.usd",
                            "env.scene.robot.spawn.usd_path=new.usd")]
    new["overrides"].append("mutation")
    assert "mutation" not in old["overrides"]


@pytest.mark.parametrize("key,value", [
    ("name", "mixed_line_1"), ("seed", 3576), ("num_envs", 1), ("num_envs", 16),
    ("seconds", 30), ("seconds", 151), ("task", "DoubleFeet-RobustLineFollow-v3"),
])
def test_no_subset_duration_or_task_change(key, value):
    original = case()
    original[key] = value
    with pytest.raises(ValueError, match="complete"):
        trace_case(original, Path("new.usd"))


@pytest.mark.parametrize("count", [0, 2])
def test_exactly_one_asset_required(count):
    original = case()
    original["overrides"] = [s for s in original["overrides"]
                             if not s.startswith("env.scene.robot.spawn.usd_path=")]
    original["overrides"] += ["env.scene.robot.spawn.usd_path=old.usd"] * count
    with pytest.raises(ValueError, match="Exactly one"):
        trace_case(original, Path("new.usd"))


@pytest.mark.parametrize("missing", [None, *PROOFS])
def test_same_run_integrity_proofs_required(tmp_path, missing):
    path = tmp_path / "trace.npz"
    path.write_bytes(b"fixture")
    receipt = dict(path=str(path), sha256=hashlib.sha256(b"fixture").hexdigest(),
                   bytes=7, step_dt_s=0.02, **dict.fromkeys(PROOFS, True))
    if missing is None:
        verify_receipt(receipt, path)
    else:
        receipt[missing] = False
        with pytest.raises(ValueError, match="nonmutation"):
            verify_receipt(receipt, path)


@pytest.mark.parametrize("key,value", [
    ("sha256", "0"*64), ("bytes", 8), ("step_dt_s", 0.002), ("path", "different.npz"),
])
def test_trace_identity_required(tmp_path, key, value):
    path = tmp_path / "trace.npz"
    path.write_bytes(b"fixture")
    receipt = dict(path=str(path), sha256=hashlib.sha256(b"fixture").hexdigest(),
                   bytes=7, step_dt_s=0.02, **dict.fromkeys(PROOFS, True))
    receipt[key] = value
    with pytest.raises(ValueError, match="identity"):
        verify_receipt(receipt, path)


def test_squared_error_fraction_not_equal_time_fraction():
    summary = dict(quality=dict(samples=100, rmse=math.sqrt(5)),
                   groups=dict(actual_support={
                       "one_foot": dict(samples=50, rmse=1.),
                       "both_feet": dict(samples=50, rmse=3.)}))
    result = support_energy(summary)
    assert result["both_feet"]["time_fraction"] == 0.5
    assert result["both_feet"]["squared_error_fraction"] == pytest.approx(0.9)
    assert result["one_foot"]["squared_error_fraction"] == pytest.approx(0.1)


def test_empty_and_zero_error_windows_do_not_invent_energy():
    for n, rmse in ((0, None), (10, 0.)):
        result = support_energy(dict(quality=dict(samples=n, rmse=rmse),
            groups=dict(actual_support={"both_feet": dict(samples=n, rmse=rmse)})))
        assert result["both_feet"]["squared_error_fraction"] is None
        assert result["both_feet"]["time_fraction"] == (None if n == 0 else 1.)


def test_unsafe_run_rejected_before_reference_io(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["trace", "--name", "../escape"])
    with pytest.raises(SystemExit):
        main()


def test_analysis_canonicalizes_relative_run_before_receipt_verification(tmp_path, monkeypatch):
    import tools.analyze_motion57 as module

    run = tmp_path / "run"
    run.mkdir()
    names = ["model" + v + "_" + n + "_trace" for v, n in JOBS]
    payload = json.dumps({"num_envs": 8, "motion_trace": {}})
    rows = [dict(name=n, trace={}, report_sha256=hashlib.sha256(payload.encode()).hexdigest())
            for n in names]
    manifest = dict(status="awaiting_analysis", design=DESIGN, model_hashes=MODELS,
                    reference_manifest_hashes=REFERENCES, jobs=JOBS, results=rows,
                    no_training=True, accepted=False, hardware_qualified=False)
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / (names[0] + ".json")).write_text(payload)

    def verify_absolute(receipt, path):
        assert path.is_absolute() and path.parent == run
        raise RuntimeError("canonical receipt path reached")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "verify_receipt", verify_absolute)
    monkeypatch.setattr(sys, "argv", ["analyze", "--run", "run",
                                    "--output", "run/analysis.json"])
    with pytest.raises(RuntimeError, match="canonical receipt path reached"):
        module.main()
    assert not (run / "analysis.json").exists()
