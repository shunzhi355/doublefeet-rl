"""Review all twelve fixed loading jobs and all first-episode physics samples."""

# ruff: noqa: E402
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/home/up70/dog/doublefeet-rl-robust")
RUN = ROOT / "outputs/physics62_three_policy_loading_20261028"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import torch
from tools.audit_loading62 import POLICIES, initial_pairing, loading_plan, validate_loading


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def per_environment_peaks(trace):
    rows = []
    for i in range(trace["active"].shape[1]):
        windows = {}
        for name, span in [
            ("all_first_episode", slice(None)),
            ("startup_first1s", slice(0, 500)),
            ("after_first1s", slice(500, None)),
        ]:
            active = trace["active"][span, i]
            window = {"samples": int(active.sum())}
            for key in ("normal_force", "joint_velocity", "motor_effort"):
                values = trace[key][span, i][active].abs()
                window[key] = (
                    {"peak": float(values.max()), "peak_by_channel": values.amax(0).tolist()}
                    if len(values)
                    else None
                )
            windows[name] = window
        rows.append({"index": i, "windows": windows})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(1)
    mp = RUN / "manifest.json"
    m = json.loads(mp.read_text())
    assert m["status"] == "awaiting_analysis" and len(m["results"]) == len(m["jobs"]) == 12
    assert m["source_commit"] == "dfa1d9404f30f96b2442bb9d0b905cb9e4c7c77b"
    assert len(m["source_hashes"]) == 434
    assert all(sha(RUN / "frozen" / n) == h for n, h in m["source_hashes"].items())
    assert (
        m["prior_review_sha256"]
        == sha(RUN / "prior_review.json")
        == "010cc993e55df671ea98cbe4f3a0224532664f100dc3681a9a37bb9007e51435"
    )
    assert b"964 passed" in (RUN / "native_tests.log").read_bytes()
    assert (
        sha(RUN / "launch.sh") == "953d5ea25f4c281ee4de97492f2e606dfd5713fdfbfca77b7e85e4e4e33c4194"
    )
    assert (
        m["no_training"]
        and not m["accepted"]
        and not m["hardware_qualified"]
        and not m["recovery_enabled"]
    )
    assert not (ROOT / "outputs/robust_holdout_3600_claim.json").exists()
    for v, (_, mh, ph) in POLICIES.items():
        assert sha(RUN / f"reference{v}_manifest.json") == mh
        assert m["model_hashes"][v] == sha(m["models"][v]) == ph
    usd = RUN / "frozen/outputs/robust_inputs/base_plus1kg.usd"
    assert sha(usd) == "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
    jobs = [
        dict(name=f"{c['name']}_model{v}", policy=v, case=c)
        for c in loading_plan(usd)
        for v in POLICIES
    ]
    assert m["jobs"] == jobs
    controls, reviewed, starts, samples = {}, [], 0, 0
    for job, row in zip(jobs, m["results"], strict=True):
        assert job["name"] == row["name"]
        rp = RUN / (row["name"] + ".json")
        tp = rp.with_suffix(".pt")
        assert sha(rp) == row["report_sha256"]
        report = json.loads(rp.read_text())
        assert sha(tp) == row["trace_sha256"] == report["trace_sha256"]
        trace = torch.load(tp, map_location="cpu", weights_only=True)
        windows = validate_loading(job["case"], report, POLICIES[job["policy"]][2], trace)
        assert windows == row["windows"]
        controls.setdefault(job["case"]["name"], report)
        pairing = initial_pairing(controls[job["case"]["name"]], report)
        assert all(pairing.values()) and pairing == row["initial_recorded_pairing"]
        assert report["survivors"] == row["survivors"]
        for i, failure in enumerate(report["first_episode_failures"]):
            mask = trace["active"][:, i]
            if not failure:
                assert mask.all()
            elif not mask.all():
                assert int(mask.sum()) % 10 == 0
        peaks = per_environment_peaks(trace)
        starts += len(peaks)
        samples += trace["active"].numel()
        reviewed.append(
            dict(
                name=row["name"],
                policy=job["policy"],
                case=job["case"]["name"],
                report_sha256=sha(rp),
                trace_sha256=sha(tp),
                survivors=report["survivors"],
                first_episode_failures=report["first_episode_failures"],
                initial_recorded_pairing=pairing,
                windows=windows,
                per_environment=peaks,
                joint_velocity_names=report["joint_velocity_names"],
                motor_effort_names=report["motor_effort_names"],
                sensor_names=report["sensor_names"],
            )
        )
    assert starts == 144 and samples == 1680000
    comparisons = []
    for offset in range(0, 12, 3):
        parent, a, b = reviewed[offset : offset + 3]
        assert parent["case"] == a["case"] == b["case"]
        changes = []
        for p, x, y in zip(
            parent["per_environment"], a["per_environment"], b["per_environment"], strict=True
        ):
            assert p["index"] == x["index"] == y["index"]
            deltas = {}
            for label in p["windows"]:
                for key in ("normal_force", "joint_velocity", "motor_effort"):
                    vals = [e["windows"][label][key] for e in (p, x, y)]
                    if all(v is not None for v in vals):
                        pv, av, bv = [v["peak"] for v in vals]
                        deltas[label + "/" + key] = {
                            "61": pv,
                            "62a": av,
                            "62b": bv,
                            "b_minus_a": bv - av,
                            "b_minus61": bv - pv,
                        }
            changes.append(
                dict(
                    index=p["index"],
                    sample_counts={
                        v: e["windows"]["all_first_episode"]["samples"]
                        for v, e in [("61", p), ("62a", x), ("62b", y)]
                    },
                    deltas=deltas,
                )
            )
        comparisons.append(dict(case=parent["case"], per_environment=changes))
    result = dict(
        run=RUN.name,
        manifest_sha256=sha(mp),
        review_source_sha256=sha(__file__),
        source_files_verified=434,
        all12_reports_and_traces_verified=True,
        all144_starts_reviewed=True,
        total_recorded_physics_environment_samples=samples,
        results=reviewed,
        comparisons=comparisons,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        simulation_rerun=False,
        independent3600_unconsumed=True,
        scope="Native500Hz sampled modeled loading only. All startup and first failing "
        "policy-step substeps retained. Per-start peak deltas are descriptive, not new gates, "
        "causal touchdown proof, independent replication, or calibrated hardware limits. "
        "Existing observer has no500Hz root yaw or sole-corner velocity; initial pairing "
        "covers only recorded domain/state/220 prefix, not full270 or RNG digests. "
        "All historical gate failures remain.",
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                path=str(args.output),
                sha256=sha(args.output),
                bytes=args.output.stat().st_size,
                starts=starts,
                physics_environment_samples=samples,
                survivors=sum(r["survivors"] for r in reviewed),
                review_source_sha256=sha(__file__),
                accepted=False,
                hardware_qualified=False,
            )
        )
    )


if __name__ == "__main__":
    main()
