"""Four fixed construction-only payload contrasts; never train or change old assets."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.prepare_distributed_payload import sha
from tools.train_robustness import freeze_source

POINT_SHA = "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"


def distribution_cases():
    return [
        dict(
            name="original_point", exact_historical_asset=True, scale=0, center_mode="existing-com"
        ),
        dict(
            name="centered_point",
            exact_historical_asset=False,
            scale=0,
            center_mode="cad-aabb-center",
        ),
        dict(
            name="centered_half_box",
            exact_historical_asset=False,
            scale=0.5,
            center_mode="cad-aabb-center",
        ),
        dict(
            name="centered_full_box",
            exact_historical_asset=False,
            scale=1,
            center_mode="cad-aabb-center",
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--native-test-log", type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe output name required")
    root = Path(__file__).resolve().parents[1]
    review_path = root / "releases/physics-loading62-review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    assert review["status"] == "complete_archived_all_three_copies_rejected_as_upgrade"
    assert not review["accepted"] and not review["hardware_qualified"]
    assert review["archive_verification"]["github_digest_and_size_verified"]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    test_log = args.native_test_log.read_text()
    assert " passed" in test_log and " failed" not in test_log and "ERROR " not in test_log
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    shutil.copy2(args.native_test_log, output / "native_tests.log")
    assets = frozen / "outputs/payload63_estimates"
    assets.mkdir()
    manifest = dict(
        status="preflight",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        previous_review_sha256=sha(review_path),
        cases=distribution_cases(),
        results=[],
        no_training=True,
        accepted=False,
        hardware_qualified=False,
        recovery_enabled=False,
        independent3600_unconsumed=True,
        user_update="1kg distributed controller/battery/camera/IMU inside body; "
        "aim geometric center.",
        scope="CAD AABB proxy and uniform boxes are estimated sensitivity cases, not calibration. "
        "Original point asset exact bytes retained; only center/inertia changes in new cases. "
        "PLA sole; PVC track unconfirmed; no friction edit. No policy rollout yet.",
    )

    def save():
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    save()
    try:
        for case in manifest["cases"]:
            manifest["current_job"] = case["name"]
            save()
            usd = assets / (case["name"] + ".usd")
            if case["exact_historical_asset"]:
                from pxr import Usd

                from tools.prepare_payload import body_properties

                original = frozen / "outputs/robust_inputs/base_plus1kg.usd"
                assert sha(original) == POINT_SHA
                shutil.copy2(original, usd)
                properties = body_properties(Usd.Stage.Open(str(usd)))
                metadata = dict(
                    payload_sha256=sha(usd),
                    bodies_after=properties,
                    source_commit=manifest["source_commit"],
                    exact_historical_point_control=True,
                    hardware_calibrated=False,
                )
                with usd.with_suffix(".json").open("x", encoding="utf-8") as stream:
                    json.dump(metadata, stream, indent=2)
                    stream.write("\n")
            else:
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.prepare_distributed_payload",
                    "--output",
                    str(usd),
                    "--envelope-scale",
                    str(case["scale"]),
                    "--center-mode",
                    case["center_mode"],
                ]
                with (output / (case["name"] + "_build.log")).open("x") as log:
                    subprocess.run(
                        command,
                        cwd=frozen,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            report_path = output / (case["name"] + ".json")
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.probe_distributed_payload",
                "--usd",
                str(usd),
                "--metadata",
                str(usd.with_suffix(".json")),
                "--output",
                str(report_path),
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
            report = json.loads(report_path.read_text())
            assert report["status"] == "preflight_pass" and report["policy_steps"] == 150
            assert report["full_inertia_orientation_verified"]
            assert report["payload_sha256"] == sha(usd)
            assert report["trace_sha256"] == sha(report_path.with_suffix(".pt"))
            manifest["results"].append(
                dict(
                    name=case["name"],
                    payload_sha256=sha(usd),
                    metadata_sha256=sha(usd.with_suffix(".json")),
                    report_sha256=sha(report_path),
                    trace_sha256=report["trace_sha256"],
                    status=report["status"],
                )
            )
            save()
        assert all(sha(frozen / n) == h for n, h in hashes.items())
        assert sha(root / "outputs/robust_inputs/base_plus1kg.usd") == POINT_SHA
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=repr(exc))
        save()
        raise
    print(json.dumps({k: manifest[k] for k in ("status", "source_commit", "results")}))


if __name__ == "__main__":
    main()
