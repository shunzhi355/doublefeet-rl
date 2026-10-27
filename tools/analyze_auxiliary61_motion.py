"""Describe all4096 frozen59/61 motion traces; no new gates or causal claims."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.analyze_motion54 import analyze_environment, error_summary
from tools.trace_auxiliary61 import DESIGN, JOBS, MANIFEST, MODELS
from tools.trace_motion57 import verify_receipt
from tools.train_payload import sha


def ac_bands(values, mask, dt):
    ids = np.flatnonzero(mask)
    if len(ids) < 20 or np.any(np.diff(ids) != 1):
        return dict(available=False, reason="Need contiguous20+sample quality window")
    x = np.asarray(values, dtype=np.float64)[ids]
    f = np.fft.rfftfreq(len(x), dt)
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)))) ** 2
    selected = f >= 0.1
    energy = p[selected].sum()
    if energy <= 1e-20:
        return dict(available=False, reason="No measurable AC power")
    edges = (0.1, 0.8, 2.2, 4.0, 10.0, 0.5 / dt + 1e-9)
    bands = {f"{lo:g}_to_{hi:g}_Hz": float(p[(f >= lo) & (f < hi)].sum() / energy)
             for lo, hi in zip(edges[:-1], edges[1:], strict=True)}
    assert abs(sum(bands.values()) - 1) < 1e-10
    peak = np.flatnonzero(selected)[np.argmax(p[selected])]
    return dict(available=True, peak_hz=float(f[peak]), fractions=bands,
                hann_ac_power_sum=float(energy),
                scope="Hann-window AC fractions0.1Hz..Nyquist; not physical energy or causation")


def transition_window(command, steps):
    if steps < 1:
        raise ValueError("Positive transition window required")
    # Reconstructed float32 command may have tiny cancellation roundoff.
    events = np.flatnonzero(np.abs(np.diff(command, prepend=command[0])) > 1e-5)
    mask = np.zeros(len(command), dtype=bool)
    for start in events:
        mask[start:min(len(mask), start + steps)] = True
    return events, mask


def summarize(data, i, dt):
    result = analyze_environment(data, i, dt)
    error = data["yaw_error"][:, i].astype(np.float64)
    actual = data["yaw_rate"][:, i].astype(np.float64)
    command = actual - error
    mask = data["quality_mask"][:, i]
    result["signal_spectra"] = {
        name: ac_bands(values, mask, dt)
        for name, values in (("actual_yaw", actual), ("command_yaw", command), ("error", error))
    }
    events, post = transition_window(command, round(1.0 / dt))
    result["command_change_times_s"] = ((events + 1) * dt).tolist()
    result["groups"]["command_transition"] = {
        "first1s_after_change": error_summary(error, mask & post),
        "outside_window": error_summary(error, mask & ~post),
    }
    total = result["quality"]
    denominator = total["samples"] * total["rmse"] ** 2 if total["samples"] else 0
    result["mean_bias_squared_fraction"] = (
        total["mean"] ** 2 / total["rmse"] ** 2 if denominator > 0 else None
    )
    result["observed_group_energy"] = {
        category: {
            label: dict(
                time_fraction=g["samples"] / total["samples"] if total["samples"] else None,
                squared_error_fraction=(g["samples"] * g["rmse"] ** 2 / denominator
                                        if denominator > 0 and g["samples"] else 0.0),
            ) for label, g in groups.items()
        } for category, groups in result["groups"].items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.output.exists() or args.output.resolve().parent != args.run:
        parser.error("Fresh output must be a direct child of the completed run")
    mp = args.run / "manifest.json"
    m = json.loads(mp.read_text())
    assert m["status"] == "awaiting_analysis" and m["design"] == DESIGN
    assert m["model_hashes"] == MODELS and m["reference_manifest_sha256"] == MANIFEST
    assert m["jobs"] == [list(j) for j in JOBS]
    assert [(r["policy"], r["seed"]) for r in m["results"]] == list(JOBS)
    assert m["no_training"] and not m["accepted"] and not m["historical_scores_replaced"]
    assert all(sha(args.run / n) == h for n, h in m["reference_file_sha256"].items())
    records = []
    for row in m["results"]:
        rp = args.run / (row["name"] + ".json")
        assert sha(rp) == row["report_sha256"]
        report = json.loads(rp.read_text())
        trace = rp.with_suffix(".npz")
        verify_receipt(row["trace"], trace)
        assert row["trace"] == report["motion_trace"] and report["num_envs"] == 512
        with np.load(trace, allow_pickle=False) as f:
            metadata = json.loads(f["metadata_utf8"].tobytes().decode())
            data = {n: f[n] for n in metadata["arrays"]}
        for name, desc in metadata["arrays"].items():
            assert list(data[name].shape) == desc["shape"]
            assert str(data[name].dtype) == desc["dtype"]
        dt = metadata["step_dt_s"]
        assert dt == 0.02 and data["quality_mask"].shape[1] == 512
        assert 1 <= data["quality_mask"].shape[0] <= 1500
        if data["quality_mask"].shape[0] < 1500:
            assert all(report["first_episode_failures"])
        old_path = args.run / f'historical{row["policy"]}_seed{row["seed"]}.json'
        old = json.loads(old_path.read_text())
        summaries = []
        for i in range(512):
            summary = summarize(data, i, dt)
            original = report["per_environment"][i]
            if original["stage_failures"] == ["no_samples"]:
                assert summary["quality"]["samples"] == 0
            else:
                assert abs(summary["quality"]["rmse"] - original["yaw_rate_rmse_rad_s"]) <= 1.1e-6
            summary.update(fresh_failures=original["stage_failures"],
                           historical_failures=old["per_environment"][i]["stage_failures"],
                           fresh_yaw_rmse=original.get("yaw_rate_rmse_rad_s"),
                           historical_yaw_rmse=old["per_environment"][i].get("yaw_rate_rmse_rad_s"))
            summaries.append(summary)
        records.append(dict(name=row["name"], policy=row["policy"], seed=row["seed"],
                            report_sha256=row["report_sha256"], trace_sha256=sha(trace),
                            initial_domain=report["initial_domain"], per_environment=summaries))
    assert sum(len(r["per_environment"]) for r in records) == 4096
    result = dict(manifest_sha256=sha(mp), analysis_source_sha256=sha(__file__), records=records,
                  scope=__doc__, all4096_retained=True, descriptive_only=True,
                  historical_scores_replaced=False, independent_acceptance=False,
                  exact_historical_trajectory_claimed=False, no_training=True,
                  accepted=False, hardware_qualified=False)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(path=str(args.output), sha256=sha(args.output), starts=4096,
                          accepted=False, hardware_qualified=False)))


if __name__ == "__main__":
    main()
