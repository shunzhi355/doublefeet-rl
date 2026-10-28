"""Construction-only512-world check of the three reviewed distributions; no learning."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from doublefeet_rl.inertia_mixture import CASE_NAMES, load_specs
from tools.train_payload import sha
from tools.train_robustness import freeze_source

PREVIOUS_REVIEW = "df7068acdf3cef56c1a6d57a95df2b32ced9bb5501d1dfa92ce73ecbb86679a4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--previous-review", type=Path, required=True)
    parser.add_argument("--native-test-log", type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe name required")
    assert sha(args.previous_review) == PREVIOUS_REVIEW
    previous = json.loads(args.previous_review.read_text())
    assert previous["status"] == "terminal600_updates_and_all192_development_starts_recomputed"
    assert (previous["passed"], previous["attempts"], previous["survivors"]) == (140, 192, 192)
    assert (
        previous["all208_raw_metric_records_recomputed"]
        and previous["original_gate_decisions_exact"]
    )
    assert not previous["accepted"] and not previous["hardware_qualified"]
    parent = args.previous_review.resolve().parent
    assert sha(parent / "manifest.json") == previous["manifest_sha256"]
    tests = args.native_test_log.read_text()
    assert " passed" in tests and " failed" not in tests and "ERROR " not in tests
    root = Path(__file__).resolve().parents[1]
    assert not (root / "outputs/robust_holdout_3600_claim.json").exists()
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    assets = frozen / "outputs/payload63_estimates"
    assets.mkdir()
    for name in CASE_NAMES:
        source = parent / "frozen/outputs/payload63_estimates" / (name + ".usd")
        metadata = json.loads(source.with_suffix(".json").read_text())
        assert sha(source) == metadata["payload_sha256"]
        for path in (source, source.with_suffix(".json")):
            shutil.copy2(path, assets / path.name)
    load_specs(assets)
    for source, name in (
        (args.previous_review, "previous_review.json"),
        (args.native_test_log, "native_tests.log"),
    ):
        shutil.copy2(source, output / name)
    manifest = dict(
        status="preflight",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_hashes=hashes,
        previous_review_sha256=PREVIOUS_REVIEW,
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
        usd = assets / "centered_full_box.usd"
        command = [
            sys.executable,
            "-u",
            "-m",
            "tools.probe_robustness",
            "--task",
            "DoubleFeet-InertiaMixtureMemoryWalk-v11",
            "--num-envs",
            "512",
            "--nominal-fraction",
            ".25",
            "--mu-range",
            ".65",
            "1.1",
            "--mu-split",
            ".8",
            "--mu-endpoint-focus",
            "--upper-mu-lag-focus",
            "--endpoint-lag-rehearsal",
            "--upper-gyro-lag-focus",
            "--usd",
            str(usd),
            "--usd-sha256",
            sha(usd),
            "--payload-metadata",
            str(usd.with_suffix(".json")),
            "--metadata-sha256",
            sha(usd.with_suffix(".json")),
            "--distribution-metadata-directory",
            str(assets),
            "--output",
            str(output / "probe.json"),
        ]
        manifest.update(current_job="probe_mixture512", command=command)
        save()
        with (output / "probe.log").open("x") as log:
            subprocess.run(
                command,
                cwd=frozen,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        report = json.loads((output / "probe.json").read_text())
        assert report["accepted_preflight"] and report["payload_first_physics_tick"] == 1
        assert report["payload_initial_runtime"]["all_full_tensors_and_com_verified"]
        assert report["payload_runtime"]["all_full_tensors_and_com_verified"]
        cases = report["payload_distribution"]["case_index"]
        strata = report["payload_distribution"]["stratum_key"]
        assert len(cases) == 512 and set(cases) == {0, 1, 2}
        for group in set(strata):
            counts = [
                sum(k == i and s == group for k, s in zip(cases, strata, strict=True))
                for i in range(3)
            ]
            assert max(counts) - min(counts) <= 1
        assert all(sha(frozen / n) == h for n, h in hashes.items())
        manifest.update(
            status="awaiting_analysis",
            report_sha256=sha(output / "probe.json"),
            case_counts=[cases.count(i) for i in range(3)],
            first_active_full_properties_verified=True,
            mass_and_rng_unchanged=True,
        )
        save()
    except Exception as exc:
        manifest.update(status="error", error=repr(exc))
        save()
        raise
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("source_hashes", "command")}))


if __name__ == "__main__":
    main()
