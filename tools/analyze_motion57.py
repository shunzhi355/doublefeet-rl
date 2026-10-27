"""Analyze all32 fixed motion57 traces without changing any historical or fresh score."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.analyze_motion54 import analyze_environment, sha
from tools.trace_motion57 import DESIGN, JOBS, MODELS, REFERENCES, verify_receipt


def support_energy(summary):
    """Squared-error fractions within this observed quality window, not causality."""
    total = summary["quality"]
    denominator = total["samples"] * total["rmse"]**2 if total["samples"] else 0.0
    result = {}
    for name, group in summary["groups"]["actual_support"].items():
        result[name] = dict(
            time_fraction=group["samples"] / total["samples"] if total["samples"] else None,
            squared_error_fraction=(group["samples"] * group["rmse"]**2 / denominator
                                    if denominator > 0 and group["samples"] else None))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.output.exists() or args.output.resolve().parent != args.run.resolve():
        parser.error("Fresh analysis output must be a direct child of its completed run")
    mp = args.run / "manifest.json"
    m = json.loads(mp.read_text())
    assert m["status"] == "awaiting_analysis" and m["design"] == DESIGN
    assert m["model_hashes"] == MODELS and m["reference_manifest_hashes"] == REFERENCES
    assert m["jobs"] == [list(job) for job in JOBS]
    expected = ["model" + v + "_" + n + "_trace" for v, n in JOBS]
    assert [row["name"] for row in m["results"]] == expected
    assert m["no_training"] and not m["accepted"] and not m["hardware_qualified"]
    records = []
    for row in m["results"]:
        rp = args.run / (row["name"] + ".json")
        assert sha(rp) == row["report_sha256"]
        report = json.loads(rp.read_text())
        path = rp.with_suffix(".npz")
        verify_receipt(row["trace"], path)
        assert row["trace"] == report["motion_trace"] and report["num_envs"] == 8
        with np.load(path, allow_pickle=False) as file:
            metadata = json.loads(file["metadata_utf8"].tobytes().decode())
            data = {name: file[name] for name in metadata["arrays"]}
        for name, description in metadata["arrays"].items():
            assert list(data[name].shape) == description["shape"]
            assert str(data[name].dtype) == description["dtype"]
        dt = metadata["step_dt_s"]
        assert dt == 0.02 and data["quality_mask"].shape[1] == 8
        assert 1 <= data["quality_mask"].shape[0] <= 7500
        if data["quality_mask"].shape[0] < 7500:
            assert all(report["first_episode_failures"])
        summaries = []
        for i in range(8):
            summary = analyze_environment(data, i, dt)
            original = report["per_environment"][i]
            # Numeric float64-vs-six-decimal float32 reduction check only; no score waiver.
            if original["stage_failures"] == ["no_samples"]:
                assert summary["quality"]["samples"] == 0
                assert report["first_episode_failures"][i]
            else:
                assert abs(summary["quality"]["rmse"] - original["yaw_rate_rmse_rad_s"]) <= 1.1e-6
            summary.update(original_yaw_rmse=original.get("yaw_rate_rmse_rad_s"),
                           original_failures=original["line_failures"],
                           observed_support_energy=support_energy(summary))
            summaries.append(summary)
        records.append(dict(name=row["name"], report_sha256=row["report_sha256"],
                            trace_sha256=row["trace"]["sha256"], per_environment=summaries))
    assert len(records) == 4 and sum(len(r["per_environment"]) for r in records) == 32
    result = dict(run=str(args.run), manifest_sha256=sha(mp),
                  analysis_source_sha256=sha(__file__), records=records,
                  scope="All32 fresh model/start instances; retain all historical/fresh failures. "
                        "No historical trajectory equality, causal effect, 500Hz peak, "
                        "independent acceptance or hardware qualification claim.",
                  accepted=False, hardware_qualified=False, no_training=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(path=str(args.output), sha256=sha(args.output),
                          records=4, starts=32, accepted=False)))


if __name__ == "__main__":
    main()
