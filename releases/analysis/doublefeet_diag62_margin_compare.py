"""Compare all archived per-start62 margins; no new simulation or acceptance gate."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path("C:/Users/user/Desktop/四足/控制/doublefeet-rl-robust")
TEMP = Path("C:/Users/user/AppData/Local/Temp")
COUNTS = {
    "factors_turns": 208,
    "interactions": 128,
    "feedback_delays": 64,
    "exposed_mixed_lines": 64,
}
suite = sys.argv[1]
assert suite in COUNTS
proofs, reports, receipts = {}, {}, {}
for arm in ("a", "b"):
    receipt = json.loads((TEMP / f"doublefeet-diag62{arm}-{suite}-receipt.json").read_text())
    path = ROOT / "outputs/archives" / f"diag62{arm}_{suite}_20261027.tar.gz"
    assert path.stat().st_size == receipt["archive"]["bytes"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["archive"]["sha256"]
    with tarfile.open(path, "r:gz") as tar:
        prefix = f"diag62{arm}_{suite}_20261027/"
        raw = tar.extractfile(prefix + "independent_review.json").read()
        assert hashlib.sha256(raw).hexdigest() == receipt["review_sha256"]
        proof = json.loads(raw)
        assert proof["summary"]["attempts"] == COUNTS[suite]
        for case in proof["all_cases"]:
            raw = tar.extractfile(prefix + case["name"] + ".json").read()
            assert hashlib.sha256(raw).hexdigest() == case["report_sha256"]
            reports[arm, case["name"]] = json.loads(raw)
    proofs[arm], receipts[arm] = proof, receipt
assert proofs["a"]["parent_manifest_sha256"] == proofs["b"]["parent_manifest_sha256"]


def metrics(e):
    return dict(
        yaw=e["yaw_rate_rmse_rad_s"],
        clear=min(f["swing_clear_fraction"] for f in e["feet_phase"]),
        stance=min(f["stance_loaded_fraction"] for f in e["feet_phase"]),
        speed=e["speed_rmse_m_s"],
        cross_track=e["cross_track_mean_m"],
        slip=e["contact_reference_slip_m_s"],
    )


rows = []
for a, b in zip(proofs["a"]["all_cases"], proofs["b"]["all_cases"], strict=True):
    assert a["name"] == b["name"] and a["attempts"] == b["attempts"]
    assert reports["a", a["name"]].get("initial_domain") == reports["b", a["name"]].get(
        "initial_domain"
    )
    values = {k: [] for k in ("61", "62a", "62b")}
    failures = []
    for pa, pb in zip(a["all_pairs"], b["all_pairs"], strict=True):
        assert pa["env"] == pb["env"] and pa["parent61"] == pb["parent61"]
        for k, e in [("61", pa["parent61"]), ("62a", pa["candidate"]), ("62b", pb["candidate"])]:
            values[k].append(metrics(e))
        if pa["candidate_failures"] or pb["candidate_failures"] or pa["parent_failures"]:
            failures.append(
                dict(
                    env=pa["env"],
                    parent61=pa["parent_failures"],
                    a=pa["candidate_failures"],
                    b=pb["candidate_failures"],
                )
            )
    assert len(values["61"]) == a["attempts"]
    stats = {}
    for key in values["61"][0]:
        arrays = {v: np.array([e[key] for e in es], dtype=float) for v, es in values.items()}
        assert all(np.isfinite(x).all() for x in arrays.values())
        stats[key] = {
            v: dict(mean=float(x.mean()), min=float(x.min()), max=float(x.max()))
            for v, x in arrays.items()
        }
        for label, other in [("b_minus_a", "62a"), ("b_minus61", "61")]:
            delta = arrays["62b"] - arrays[other]
            stats[key][label] = dict(
                mean=float(delta.mean()), min=float(delta.min()), max=float(delta.max())
            )
    rows.append(
        dict(
            case=a["name"],
            attempts=a["attempts"],
            passed={"62a": a["passed"], "62b": b["passed"]},
            metrics=stats,
            failures=failures,
            all_original_indices_included=True,
        )
    )
assert sum(r["attempts"] for r in rows) == COUNTS[suite]
print(
    json.dumps(
        dict(
            suite=suite,
            attempts=COUNTS[suite],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            archives={a: r["archive"]["sha256"] for a, r in receipts.items()},
            cases=rows,
            simulation_rerun=False,
            accepted=False,
            hardware_qualified=False,
        scope="All starts, equally weighted within each fixed case. Delta signs are "
        "descriptive, not new gates, independent samples, causal attribution "
        "or proof of hardware improvement.",
        )
    )
)
