"""Descriptive50Hz motion summaries; no policy, reward or acceptance changes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error_summary(error, mask):
    values = np.asarray(error, dtype=np.float64)[mask]
    if not values.size:
        return dict(samples=0, mean=None, rmse=None, abs_p95=None, std=None)
    return dict(samples=int(values.size), mean=float(values.mean()),
                rmse=float(np.sqrt(np.mean(values**2))), std=float(values.std()),
                abs_p95=float(np.quantile(np.abs(values), 0.95)))


def correlation(a, b, mask):
    a, b = np.asarray(a, dtype=np.float64)[mask], np.asarray(b, dtype=np.float64)[mask]
    if a.size < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spectrum(error, mask, dt):
    indices = np.flatnonzero(mask)
    if indices.size < 20 or np.any(np.diff(indices) != 1):
        return dict(available=False, reason="Need a contiguous first-episode quality window")
    x = np.asarray(error, dtype=np.float64)[indices]
    power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))**2
    frequency = np.fft.rfftfreq(len(x), dt)
    selected = (frequency >= 0.1) & (frequency <= 10.0)
    total = power[selected].sum()
    if total <= 1e-20:
        return dict(available=False, reason="No measurable AC power")
    peak = np.flatnonzero(selected)[np.argmax(power[selected])]
    return dict(available=True, peak_hz=float(frequency[peak]),
                one_hz_band_fraction=float(power[(frequency >= 0.8) &
                                                (frequency <= 1.2)].sum() / total),
                two_hz_band_fraction=float(power[(frequency >= 1.8) &
                                                (frequency <= 2.2)].sum() / total),
                scope="Hann-window AC power, fractions within0.1..10Hz; descriptive only")


def analyze_environment(data, i, dt):
    error = data["yaw_error"][:, i].astype(np.float64)
    quality = data["quality_mask"][:, i]
    active = data["first_active"][:, i]
    time = (np.arange(len(error)) + 1) * dt
    command = data["yaw_rate"][:, i].astype(np.float64) - error
    actual = data["contact"][:, i].astype(np.int32)
    desired = (data["desired_contact"][:, i] >= 0.5).astype(np.int32)
    impulse = np.zeros(len(error), dtype=bool)
    count = data["push_count"][:, i]
    events = np.flatnonzero(np.diff(count, prepend=count[0]) > 0)
    nonzero = []
    for start in events:
        if np.linalg.norm(data["push_delta"][start, i]) > 0:
            nonzero.append(int(start))
            impulse[start:min(len(error), start + round(0.5 / dt))] = True
    groups = {}
    labels = ("neither_foot", "foot0_only", "foot1_only", "both_feet")
    for name, contact in (("actual_support", actual), ("desired_support", desired)):
        code = contact[:, 0] + 2 * contact[:, 1]
        groups[name] = {label: error_summary(error, quality & (code == value))
                        for value, label in enumerate(labels)}
    groups["command_turn"] = {
        "negative_below_minus0p03": error_summary(error, quality & (command < -0.03)),
        "near_zero_within0p03": error_summary(error, quality & (np.abs(command) <= 0.03)),
        "positive_above0p03": error_summary(error, quality & (command > 0.03)),
    }
    groups["impulse_window"] = {
        "first0p5s_after_nonzero_push": error_summary(error, quality & impulse),
        "outside_window": error_summary(error, quality & ~impulse),
    }
    roll_rate = np.gradient(data["roll"][:, i].astype(np.float64), dt)
    return dict(index=i, quality=error_summary(error, quality),
                startup_first_second=error_summary(error, active & (time <= 1.0)),
                spectrum=spectrum(error, quality, dt), groups=groups,
                nonzero_push_times_s=[float(time[k]) for k in nonzero],
                roll_rate_yaw_error_correlation=correlation(roll_rate, error, quality),
                joint_qdot_yaw_error_correlation=[
                    correlation(data["qdot"][:, i, j], error, quality)
                    for j in range(data["qdot"].shape[-1])],
                caveat="Temporal correlation/group differences are not causal ablations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != args.run.resolve():
        parser.error("Fresh analysis output must be a direct child of the completed run")
    mp = args.run / "manifest.json"
    m = json.loads(mp.read_text())
    observational = m.get("design") == "same_run_nonmutation_after_repeatability54"
    assert m["status"] == "awaiting_analysis"
    assert len(m["results"]) == (6 if observational else 8)
    if observational:
        assert m["repeatability_manifest_sha256"] == (
            "7303312ae383db0131f83aa5dddebf0595382feb820e13528b1655adf5099ba9")
    records = []
    for row in m["results"]:
        if row["trace"] is None:
            continue
        report_path = args.run / (row["name"] + ".json")
        assert sha(report_path) == row["report_sha256"]
        report = json.loads(report_path.read_text())
        path = args.run / (row["name"] + ".npz")
        assert sha(path) == row["trace"]["sha256"]
        with np.load(path, allow_pickle=False) as file:
            metadata = json.loads(file["metadata_utf8"].tobytes().decode())
            data = {name: file[name] for name in metadata["arrays"]}
        for name, description in metadata["arrays"].items():
            assert list(data[name].shape) == description["shape"]
            assert str(data[name].dtype) == description["dtype"]
        dt = metadata["step_dt_s"]
        assert dt == 0.02 and data["quality_mask"].shape[1] == report["num_envs"]
        summaries = []
        for i in range(report["num_envs"]):
            summary = analyze_environment(data, i, dt)
            original = report["per_environment"][i]
            # CPU float64 versus original Torch float32 six-decimal reduction only.
            # This does NOT change the original score, gate or replay equality.
            assert abs(summary["quality"]["rmse"] - original["yaw_rate_rmse_rad_s"]) <= 1.1e-6
            summary["original_yaw_rmse"] = original["yaw_rate_rmse_rad_s"]
            summary["original_failures"] = original[
                "line_failures" if "LineFollow" in report["task"] else "stage_failures"]
            summaries.append(summary)
        records.append(dict(name=row["name"], report_sha256=row["report_sha256"],
                            trace_sha256=row["trace"]["sha256"], per_environment=summaries))
    result = dict(run=str(args.run), manifest_sha256=sha(mp),
                  analysis_source_sha256=sha(__file__), records=records,
                  scope="All64 traced start/model instances, not independent or causal. " + (
                      "Six same-run-integrity traces after fixed repeatability audit; "
                      "historical scores retained, no exact historical trajectory claim."
                      if observational else
                      "All8 replay reports and2 on/off pairs previously exact; no gate change."),
                  accepted=False, hardware_qualified=False, no_training=True)
    assert len(records) == 6 and sum(len(r["per_environment"]) for r in records) == 64
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(path=str(args.output), sha256=sha(args.output),
                          records=len(records), starts=64, accepted=False)))


if __name__ == "__main__":
    main()
