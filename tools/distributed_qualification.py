"""Explicit three-asset qualification preparation; never claims seeds or runs simulation."""

import json
from pathlib import Path

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES, load_specs
from tools.train_payload import sha


def validate_complete_review(development, review, candidate_sha):
    """A green basic48 is insufficient when any original192 or auxiliary512 failed."""
    if (
        development.get("status") != "awaiting_analysis"
        or development.get("observation_contract") != "v5_requested_action_memory_270"
        or development.get("candidate_sha256") != candidate_sha
        or review.get("candidate_sha256") != candidate_sha
        or review.get("status") != "terminal600_updates_and_all192_development_starts_recomputed"
        or tuple(review.get(k) for k in ("passed", "attempts", "survivors")) != (192, 192, 192)
        or not review.get("all208_raw_metric_records_recomputed")
        or not review.get("original_gate_decisions_exact")
        or review.get("accepted") is not False
        or review.get("hardware_qualified") is not False
    ):
        raise ValueError("Require exact complete192-start raw review of the selected mixture model")
    auxiliary = review.get("auxiliary", {})
    if tuple(auxiliary.get(k) for k in ("passed", "attempts", "survivors")) != (512, 512, 512):
        raise ValueError("All512 auxiliary gates must pass before consuming independent seeds")
    post = [r for r in development["results"] if r["name"].startswith("after_")]
    if sum(r["attempts"] for r in post) != 192 or any(
        r["passed"] != r["attempts"] or r["survivors"] != r["attempts"] for r in post
    ):
        raise ValueError("Extended development results contradict complete192-start readiness")


def verify_readiness(manifest_path, review_path, review_sha256, source_assets):
    """Check exact reviewed sources, cases and all raw receipts before any seed claim.

    Prior independent review supplies metric recomputation. This verifies those exact
    bytes remain present; external loading, replay and deployment review are separate.
    """
    from tools.train_distributed_payload import development_cases

    manifest_path, review_path, source_assets = (
        Path(value).resolve() for value in (manifest_path, review_path, source_assets)
    )
    if sha(review_path) != review_sha256:
        raise ValueError("Finite development review checksum mismatch")
    development = json.loads(manifest_path.read_text())
    review = json.loads(review_path.read_text())
    validate_complete_review(development, review, sha(development["candidate"]))
    if review["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Development manifest changed after raw review")
    original_assets = manifest_path.parent / "frozen/outputs/payload63_estimates"
    if (development["cases"], development["extended_cases"]) != development_cases(original_assets):
        raise ValueError("Require all original distributed192 development cases")
    frozen = manifest_path.parent / "frozen"
    if not development["source_hashes"] or review.get("source_files_verified") != len(
        development["source_hashes"]
    ):
        raise ValueError("Incomplete reviewed development source inventory")
    for name, digest in development["source_hashes"].items():
        if sha(frozen / name) != digest:
            raise ValueError("Reviewed development source changed: " + name)
    goldens = {r["name"]: r for r in review["reviewed"]}
    results = development["results"]
    if len(goldens) != 15 or set(goldens) != {r["name"] for r in results}:
        raise ValueError("Missing original control/post-training raw receipts")
    for row in results:
        checked = goldens[row["name"]]
        for key in ("passed", "attempts", "survivors", "report_sha256", "motion_sha256"):
            if row[key] != checked[key]:
                raise ValueError("Raw review contradicts development result")
        for suffix, key in ((".json", "report_sha256"), ("_motion.npz", "motion_sha256")):
            if sha(manifest_path.parent / (row["name"] + suffix)) != row[key]:
                raise ValueError("Reviewed metric/trace bytes changed: " + row["name"])
    from tools.compare_auxiliary52 import validate_auxiliary

    auxiliary_path = frozen / "outputs/iterations" / manifest_path.parent.name / "evaluation.json"
    auxiliary = json.loads(auxiliary_path.read_text())
    auxiliary_case = dict(
        task=development["training_task"], seed=development["training_seed"] + 100,
        num_envs=512, seconds=30,
        overrides=[s for s in development["training_overrides"] if s.startswith("env.")],
    )
    if validate_auxiliary(auxiliary_case, auxiliary, development["candidate"]) != 512:
        raise ValueError("Actual auxiliary report does not pass all512 original gates")
    for name, key in (("probe_payload_curriculum.json", "payload_probe_sha256"),
                      ("probe_learning_rate.json", "learning_rate_probe_sha256")):
        if sha(manifest_path.parent / name) != development[key]:
            raise ValueError("Native physical/checkpoint preflight bytes changed")
    specs = load_specs(source_assets)
    for case, spec in zip(CASE_NAMES, specs, strict=True):
        if sha(source_assets / (case + ".usd")) != spec["payload_sha256"]:
            raise ValueError("Reviewed distribution asset checksum mismatch: " + case)
    if review["payload_sha256"] != specs[-1]["payload_sha256"]:
        raise ValueError("Finite review belongs to a different payload set")
    return dict(
        development_manifest_sha256=sha(manifest_path),
        development_review_sha256=review_sha256,
        candidate_sha256=development["candidate_sha256"],
        source_files_verified=len(development["source_hashes"]),
        original208_raw_record_receipts_verified=True,
        auxiliary_report_sha256=sha(auxiliary_path),
        all192_development_and512_auxiliary_pass=True,
        payload_cases=list(CASE_NAMES),
        metadata_sha256=list(METADATA_HASHES),
        payload_sha256=[spec["payload_sha256"] for spec in specs],
        scope="Readiness integrity only; loading/replay/interface review still required. "
        "No seed claim, simulation, qualification result or hardware claim.",
    )


def distributed_plan(assets, plan_builder, *, seed_block):
    if type(seed_block) is not int or seed_block != 3600:
        raise ValueError("Distributed qualification requires the unconsumed3600 block")
    result = []
    for name in CASE_NAMES:
        for case in plan_builder(Path(assets) / (name + ".usd"), memory=True,
                                 seed_block=seed_block):
            result.append(case | dict(name=name + "__" + case["name"], payload_case=name,
                                      original_case_name=case["name"]))
    return result
