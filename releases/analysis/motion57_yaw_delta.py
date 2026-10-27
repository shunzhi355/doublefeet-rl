"""Descriptive scale check for one fixed proposed50Hz yaw-change cost; no search."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cost(current, previous):
    return np.minimum(((current - previous) / .02) ** 2, 25.)


assert np.array_equal(cost(np.array([0., .02, .04, 100.]), np.zeros(4)), [0., 1., 4., 25.])
t = np.arange(5000) * .02
signal1, signal9 = (.03 * np.sin(2 * np.pi * f * t) for f in (1, 9))
frequency_ratio = np.mean(np.diff(signal9)**2) / np.mean(np.diff(signal1)**2)
assert 72 < frequency_ratio < 74
archive = Path(sys.argv[1])
assert sha(archive.read_bytes()) == "c7a4ff06d7724d57c9da90f164e21b57a5c50228a8a1900d715b4aed0bd9d891"
run = "motion57_line_support_diagnostic_20261027"
rows = []
with tarfile.open(archive, "r:gz") as tar:
    def read(name):
        return tar.extractfile(run + "/" + name).read()

    mb = read("manifest.json")
    assert sha(mb) == "6af11cfaa063d6a54e8303cdd89fad1302a4ca2360251f7682f62e6cf46117d6"
    manifest = json.loads(mb)
    for job in manifest["results"]:
        rb, nb = read(job["name"] + ".json"), read(job["name"] + ".npz")
        assert sha(rb) == job["report_sha256"] and sha(nb) == job["trace"]["sha256"]
        report = json.loads(rb)
        with np.load(io.BytesIO(nb), allow_pickle=False) as z:
            for env in range(8):
                idx = np.flatnonzero(z["quality_mask"][:, env])
                assert np.array_equal(idx, np.arange(50, 7500))
                y = z["yaw_rate"][:, env].astype(np.float64)
                error = z["yaw_error"][:, env].astype(np.float64)
                delta = y[idx] - y[idx - 1]
                actual_cost = cost(y[idx], y[idx - 1])
                baseline = 5 * np.minimum((error[idx] / .06)**2, 25)
                assert abs(np.sqrt(np.mean(error[idx]**2)) -
                           report["per_environment"][env]["yaw_rate_rmse_rad_s"]) < 1.1e-6
                rows.append(dict(job=job["name"], env=env, trace_sha256=job["trace"]["sha256"],
                    delta_rms_rad_s=float(np.sqrt(np.mean(delta**2))),
                    max_abs_delta_rad_s=float(np.abs(delta).max()),
                    cap_fraction=float(np.mean(np.abs(delta) >= .1)),
                    proposed_mean_cost_before_dt=float(.1 * actual_cost.mean()),
                    existing_base_yaw_mean_cost_before_dt=float(baseline.mean()),
                    extra_to_base_yaw_ratio=float(.1 * actual_cost.mean() / baseline.mean())))
assert len(rows) == 32
print(json.dumps(dict(starts=32, records=rows, source_sha256=sha(Path(__file__).read_bytes()),
    archive_sha256=sha(archive.read_bytes()), fixed_delta_tolerance_rad_s=.02, fixed_weight=-.1,
    fixed_cap=25., sampling_hz=50, equal_amplitude_9Hz_vs1Hz_squared_delta_ratio=frequency_ratio,
    synthetic_checks_passed=True, simulation_rerun=False, accepted=False, hardware_qualified=False,
    scope="Descriptive offline all32trace scale check for one fixed proposal. Truebodyyaw, not actorIMU, firstdifference per20ms; not command-error difference, not physicalaccelerationsafety limit or500Hz impactmeasurement. Clippinganddt fixed; no weight sweep. Newcost could impede fastbalance/turnresponse ortradeoffclearance; native checks andunchangedfullgates required."), allow_nan=False))
