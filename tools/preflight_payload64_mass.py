"""Four construction checks at existing mass endpoints; no learning or range extension."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.prepare_distributed_payload import sha
from tools.probe_distributed_payload import expected_mass_contrast, verify_body
from tools.train_robustness import freeze_source


def mass_cases():
    return [
        dict(name=f"{distribution}_{label}", distribution=distribution, mass_delta_kg=delta)
        for distribution in ("centered_half_box", "centered_full_box")
        for label, delta in (("minus01", -0.1), ("plus01", 0.1))
    ]


def verify_mass_preflight(path, construction_review):
    """Recheck original raw samples and all recorded tensors, not just pass booleans."""
    import torch

    from tools.probe_physics_impacts import trace_summary

    path = Path(path)
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "awaiting_analysis"
    assert manifest["cases"] == mass_cases() and len(manifest["results"]) == 4
    assert manifest["no_training"] and not manifest["accepted"]
    frozen = path.parent / "frozen"
    assert all(sha(frozen / n) == h for n, h in manifest["source_hashes"].items())
    references = {r["name"]: r for r in construction_review["cases"]}
    rows = []
    for case, row in zip(mass_cases(), manifest["results"], strict=True):
        assert row["name"] == case["name"]
        report_path = path.parent / (case["name"] + ".json")
        assert sha(report_path) == row["report_sha256"]
        report = json.loads(report_path.read_text())
        asset = frozen / "outputs/payload63_estimates" / (case["distribution"] + ".usd")
        meta = json.loads(asset.with_suffix(".json").read_text())
        reference = references[case["distribution"]]
        assert sha(asset) == reference["payload_sha256"] == report["payload_sha256"]
        assert (
            sha(asset.with_suffix(".json"))
            == reference["metadata_sha256"]
            == report["metadata_sha256"]
        )
        assert (
            report["probe_sha256"]
            == manifest["source_hashes"]["tools/probe_distributed_payload.py"]
        )
        assert report["task"] == "DoubleFeet-MemoryRobustWalk-v5"
        assert report["mass_delta_kg"] == case["mass_delta_kg"]
        expected = expected_mass_contrast(meta, case["mass_delta_kg"])
        assert report["expected_runtime_bodies"] == expected
        assert report["status"] == "preflight_pass" and report["policy_steps"] == 150
        assert report["neutral_actions_only"] and report["first_failure_tick"] is None
        assert (
            report["mass_variation_inertia_held_fixed"]
            and report["full_inertia_orientation_verified"]
        )
        assert report["initial_physics_tick"] == 1
        assert report["first_active_step_solver_properties_verified"]
        assert len(report["first_ten_physics_properties"]) == 10
        assert report["initial"] == report["first_ten_physics_properties"][0]
        for snapshot in [
            report["initial"],
            report["final"],
            *report["first_ten_physics_properties"],
        ]:
            assert snapshot["solver_properties_verified"]
            assert set(snapshot["bodies"]) == set(expected)
            for name, actual in snapshot["bodies"].items():
                for prefix in ("", "newton_", "solver_"):
                    verify_body(
                        actual[prefix + "mass_kg"],
                        actual[prefix + "com_m"],
                        actual[prefix + "inertia_body_kg_m2"],
                        expected[name],
                    )
        trace_path = report_path.with_suffix(".pt")
        assert sha(trace_path) == row["trace_sha256"] == report["trace_sha256"]
        trace = torch.load(trace_path, weights_only=True, map_location="cpu")
        assert trace["active"].shape == (1500, 1) and trace["active"].all()
        assert all(torch.isfinite(value).all() for value in trace.values())
        assert (
            trace_summary(trace, report["foot_sensor_indices_right_left"], 0.002)
            == report["summary"]
        )
        rows.append(
            dict(
                name=case["name"],
                report_sha256=sha(report_path),
                trace_sha256=sha(trace_path),
                mass_delta_kg=case["mass_delta_kg"],
            )
        )
    return dict(
        status="four_mass_endpoints_full_tensor_and_raw_trace_verified",
        manifest_sha256=sha(path),
        results=rows,
        all6000_physics_samples_recomputed=True,
        all_four_first_ten_active_solver_properties_recomputed=True,
        no_training=True,
        accepted=False,
        hardware_qualified=False,
        scope="Existing +/-0.1kg mass domain with inertia/CoM held fixed; "
        "not a constant-density model.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--preflight-review", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--native-test-log", type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("New safe name required")
    assert sha(args.preflight_review) == args.review_sha256
    review = json.loads(args.preflight_review.read_text())
    assert review["status"] == "all_four_construction_preflights_reviewed"
    assert review["all_four_initial_and_final_full_inertia_tensors_verified"]
    assert review["all6000_physics_samples_recomputed"] and not review["accepted"]
    assert sha(args.preflight_review.parent / "manifest.json") == review["manifest_sha256"]
    test_log = args.native_test_log.read_text()
    assert " passed" in test_log and " failed" not in test_log and "ERROR " not in test_log
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assets = frozen / "outputs/payload63_estimates"
    assets.mkdir()
    for row in review["cases"]:
        if row["name"] not in {c["distribution"] for c in mass_cases()}:
            continue
        for suffix, key in ((".usd", "payload_sha256"), (".json", "metadata_sha256")):
            source = (
                args.preflight_review.parent
                / "frozen/outputs/payload63_estimates"
                / (row["name"] + suffix)
            )
            assert sha(source) == row[key]
            shutil.copy2(source, assets / source.name)
    shutil.copy2(args.preflight_review, output / "construction_review.json")
    shutil.copy2(args.native_test_log, output / "native_tests.log")
    manifest = dict(
        status="preflight",
        cases=mass_cases(),
        results=[],
        source_hashes=hashes,
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        construction_review_sha256=args.review_sha256,
        no_training=True,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        independent3600_unconsumed=True,
    )

    def save():
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )

    save()
    try:
        for case in mass_cases():
            manifest["current_job"] = case["name"]
            save()
            usd = assets / (case["distribution"] + ".usd")
            report = output / (case["name"] + ".json")
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.probe_distributed_payload",
                "--usd",
                str(usd),
                "--metadata",
                str(usd.with_suffix(".json")),
                "--mass-delta",
                str(case["mass_delta_kg"]),
                "--output",
                str(report),
            ]
            with (output / (case["name"] + ".log")).open("x") as log:
                subprocess.run(
                    command,
                    cwd=frozen,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            manifest["results"].append(
                dict(
                    name=case["name"],
                    report_sha256=sha(report),
                    trace_sha256=sha(report.with_suffix(".pt")),
                )
            )
            save()
        manifest["status"] = "awaiting_analysis"
        save()
        verified = verify_mass_preflight(output / "manifest.json", review)
        with (output / "independent_review.json").open("x") as stream:
            json.dump(verified, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except Exception as exc:
        manifest.update(status="error", error=repr(exc))
        save()
        raise
    print(json.dumps(verified))


if __name__ == "__main__":
    main()
