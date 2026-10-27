"""All4096 archived-trace contact-onset associations, never a causal impact test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def window(events, steps):
    m = np.zeros(len(events), dtype=bool)
    for t in np.flatnonzero(events):
        m[t : min(len(m), t + steps)] = True
    return m


def summarize(error, quality, contact, height):
    # Contact is the existing evaluator threshold, not independent force evidence.
    onset = contact & ~np.r_[contact[:1], contact[:-1]]
    event = onset.any(-1)
    denom = float(np.sum(error[quality] ** 2))
    groups = {}
    for steps in (1, 3, 5):
        inside = quality & window(event, steps)
        outside = quality & ~inside

        def metric(mask):
            n = int(mask.sum())
            energy = float(np.sum(error[mask] ** 2))
            return dict(
                samples=n,
                squared_error_sum=energy,
                rmse=(energy / n) ** 0.5 if n else None,
                time_fraction=n / int(quality.sum()),
                error_energy_fraction=energy / denom,
            )

        groups[str(steps * 0.02) + "s"] = dict(inside=metric(inside), outside=metric(outside))
    incoming = []
    for foot in range(2):
        ids = np.flatnonzero(onset[:, foot] & quality)
        ids = ids[ids >= 2]
        ids = ids[quality[ids - 1] & quality[ids - 2]]
        v = (height[ids - 1, foot] - height[ids - 2, foot]) / 0.02
        incoming.append(
            dict(
                events=len(ids),
                mean_reference_vertical_finite_difference=float(v.mean()) if len(v) else None,
                minimum=float(v.min()) if len(v) else None,
                p05=float(np.quantile(v, 0.05)) if len(v) else None,
                downward_fraction=float((v < 0).mean()) if len(v) else None,
            )
        )
    return dict(
        samples=int(quality.sum()),
        squared_error_sum=denom,
        any_foot_onsets=int((event & quality).sum()),
        windows=groups,
        incoming_foot_reference_velocity_estimates=incoming,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    m = json.loads((args.run / "manifest.json").read_text())
    assert (
        sha(args.run / "manifest.json")
        == "87e520df16ee3cd01a0aaffcce0cb0c5294733e3f4caf95e144cade14af11ed7"
    )
    assert m["status"] == "awaiting_analysis" and len(m["results"]) == 8
    z = np.zeros(20, dtype=bool)
    z[3] = True
    z[19] = True
    assert np.flatnonzero(window(z, 3)).tolist() == [3, 4, 5, 19]
    records = []
    cohorts = []
    for row in m["results"]:
        p = args.run / (row["name"] + ".npz")
        assert sha(p) == row["trace"]["sha256"]
        rp = args.run / (row["name"] + ".json")
        assert sha(rp) == row["report_sha256"]
        report = json.loads(rp.read_text())
        with np.load(p, allow_pickle=False) as f:
            e = f["yaw_error"].astype(np.float64)
            q = f["quality_mask"]
            c = f["contact"].astype(bool)
            height = f["foot_height"].astype(np.float64)
        assert e.shape == q.shape == (1500, 512) and c.shape == height.shape == (1500, 512, 2)
        assert not np.any(q[:50]) and np.all(q[50:])
        es = []
        for i in range(512):
            s = summarize(e[:, i], q[:, i], c[:, i], height[:, i])
            metric = report["per_environment"][i]
            assert (
                abs((s["squared_error_sum"] / s["samples"]) ** 0.5 - metric["yaw_rate_rmse_rad_s"])
                <= 1.1e-6
            )
            es.append(dict(index=i, fresh_failures=metric["stage_failures"], **s))
        records.append(
            dict(
                name=row["name"],
                policy=row["policy"],
                seed=row["seed"],
                trace_sha256=row["trace"]["sha256"],
                per_environment=es,
            )
        )

        def pooled(ids, es=es):
            total = sum(es[i]["squared_error_sum"] for i in ids)
            n = sum(es[i]["samples"] for i in ids)
            return dict(
                n=len(ids),
                windows={
                    k: dict(
                        time_fraction=sum(es[i]["windows"][k]["inside"]["samples"] for i in ids)
                        / n,
                        error_energy_fraction=sum(
                            es[i]["windows"][k]["inside"]["squared_error_sum"] for i in ids
                        )
                        / total,
                    )
                    for k in ("0.02s", "0.06s", "0.1s")
                },
            )

        domain = report["initial_domain"]
        low = [
            i
            for i in range(512)
            if domain["contact_mu"][i] <= 0.800001 and domain["base_mass_kg"][i] > 1.2972328
        ]
        cohorts.append(dict(name=row["name"], all=pooled(range(512)), low_mu_heavy=pooled(low)))
    output = dict(
        source_sha256=sha(__file__),
        manifest_sha256=sha(args.run / "manifest.json"),
        all4096_checked=True,
        records=records,
        cohorts=cohorts,
        simulation_rerun=False,
        accepted=False,
        hardware_qualified=False,
        scope="Fixed1/3/5sample windows after either threshold contact onset, "
        "all4096existing50Hz traces. Includes contact chatter; association not causal, "
        "true touchdown impact or500Hz force evidence. Incoming velocity is a "
        "two-preceding50Hz sample finite difference of foot reference height, "
        "not instantaneous foot/sole-corner landing speed. Historical and fresh scores unchanged.",
    )
    with args.output.open("x") as f:
        json.dump(output, f, allow_nan=False)
    failures = [
        dict(name=r["name"], **e)
        for r in records
        for e in r["per_environment"]
        if e["fresh_failures"]
    ]
    print(
        json.dumps(
            dict(
                path=str(args.output),
                sha256=sha(args.output),
                cohorts=cohorts,
                failures=failures,
                all4096_checked=True,
                simulation_rerun=False,
                accepted=False,
            )
        )
    )


if __name__ == "__main__":
    main()
