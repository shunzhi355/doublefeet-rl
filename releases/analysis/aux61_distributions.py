"""Descriptive complete2048 five-policy distributions, all exposed conditions retained."""

import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


p = Path(sys.argv[1])
expected = sys.argv[2]
assert digest(p.read_bytes()) == expected
run = "aux61_three_seed_controls_20261027"


def stats(values):
    assert values and all(math.isfinite(x) for x in values)
    v = sorted(values)

    def q(f):
        pos = (len(v) - 1) * f
        lo = int(pos)
        hi = min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (pos - lo)

    return dict(
        n=len(v), mean=sum(v) / len(v), min=v[0], p05=q(0.05), median=q(0.5), p95=q(0.95), max=v[-1]
    )


assert stats([0.0, 1.0, 2.0, 3.0])["median"] == 1.5
rows = []
with tarfile.open(p, "r:gz") as tar:

    def read(n):
        return tar.extractfile(run + "/" + n).read()

    manifest_bytes = read("manifest.json")
    manifest = json.loads(manifest_bytes)
    assert (
        manifest["status"] == "awaiting_analysis"
        and manifest["candidate_sha256"]
        == "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872"
    )
    cb = read("comparison.json")
    assert digest(cb) == manifest["comparison_sha256"]
    comparisons = json.loads(cb)
    assert [c["seed"] for c in comparisons] == [217, 216, 215, 214]
    for c in comparisons:
        seed = c["seed"]
        name = "reference61_seed217.json" if seed == 217 else f"candidate61_seed{seed}.json"
        b = read(name)
        h = (
            manifest["reference_file_sha256"][name]
            if seed == 217
            else next(
                r["report_sha256"]
                for r in manifest["results"]
                if r["name"] == f"candidate61_seed{seed}"
            )
        )
        assert digest(b) == h
        report = json.loads(b)
        domain = report["initial_domain"]
        assert len(c["pairs"]) == 512 and [x["env"] for x in c["pairs"]] == list(range(512))
        assert all(x["policy61"] == report["per_environment"][x["env"]] for x in c["pairs"])
        groups = {"all": list(range(512))}
        for value in (0, 1):
            groups[f"action_delay_{value}"] = [
                i for i in range(512) if domain["action_delay_steps"][i] == value
            ]
            for kind, delays in domain["measurement_delay_steps"].items():
                groups[f"{kind}_delay_{value}"] = [i for i in range(512) if delays[i] == value]
        groups["mu_at_lower_endpoint"] = [
            i for i in range(512) if abs(domain["contact_mu"][i] - 0.65) < 1e-6
        ]
        groups["mu_above_lower_endpoint"] = [
            i for i in range(512) if domain["contact_mu"][i] > 0.65 + 1e-6
        ]
        assert set(groups["mu_at_lower_endpoint"]) | set(groups["mu_above_lower_endpoint"]) == set(
            range(512)
        )
        out = {}
        for label, ids in groups.items():
            if not ids:
                out[label] = dict(n=0, policies={})
                continue
            policies = {}
            for k in (57, 58, 59, 60, 61):
                es = [c["pairs"][i][f"policy{k}"] for i in ids]
                policies[str(k)] = dict(
                    passed=sum(not e["stage_failures"] for e in es),
                    yaw=stats([e["yaw_rate_rmse_rad_s"] for e in es]),
                    minimum_foot_clearance_fraction=stats(
                        [min(f["swing_clear_fraction"] for f in e["feet_phase"]) for e in es]
                    ),
                    minimum_foot_stance_fraction=stats(
                        [min(f["stance_loaded_fraction"] for f in e["feet_phase"]) for e in es]
                    ),
                )
            out[label] = dict(n=len(ids), policies=policies)
        pairs = c["pairs"]
        diff = {}
        for k in (57, 59, 60):
            yaw = [
                x["policy61"]["yaw_rate_rmse_rad_s"] - x[f"policy{k}"]["yaw_rate_rmse_rad_s"]
                for x in pairs
            ]
            clear = [
                min(f["swing_clear_fraction"] for f in x["policy61"]["feet_phase"])
                - min(f["swing_clear_fraction"] for f in x[f"policy{k}"]["feet_phase"])
                for x in pairs
            ]
            diff[str(k)] = dict(
                yaw_delta=stats(yaw),
                clearance_fraction_delta=stats(clear),
                yaw_improved=sum(v < 0 for v in yaw),
                yaw_worsened=sum(v > 0 for v in yaw),
                clearance_improved=sum(v > 0 for v in clear),
                clearance_worsened=sum(v < 0 for v in clear),
            )
        rows.append(dict(seed=seed, groups=out, paired_differences=diff))
assert len(rows) == 4
print(
    json.dumps(
        dict(
            archive_sha256=expected,
            manifest_sha256=digest(manifest_bytes),
            comparison_sha256=manifest["comparison_sha256"],
            records=rows,
            all2048_used=True,
            simulation_rerun=False,
            source_sha256=digest(Path(__file__).read_bytes()),
        scope=(
            "Descriptive post-hoc distributions and fixed physical-domain groups, "
            "not causal effects, independent cohorts, qualification, or full-state/RNG "
            "replay. Same-env metrics may be dependent; no significance claims. "
            "Detailed all512 cases remain in archived comparison."
        ),
            accepted=False,
            hardware_qualified=False,
        ),
        allow_nan=False,
    )
)
