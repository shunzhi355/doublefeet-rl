"""Post-hoc development contrasts on EXPOSED round50 failures, never qualification.

Twelve30s snippets, fixed candidate and original physics/noise/startup. No training,
seed claim, gate changes or model promotion. Full150/600s qualification is separate.
"""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

from tools.diagnose_robustness import evaluation_command, validate_report
from tools.qualify_robustness import holdout_plan
from tools.train_payload import sha
from tools.train_robustness import freeze_source

CANDIDATE_SHA = "98d7df0936df7aaa4bcaff6278aaa43b788bb37d75134574c810d1c5b7b2fdef"
PARENT_MANIFEST_SHA = "28c24e646dd57d8ef05e0a281a5e3144a4da678da86c5f3bf1df482c70a20aac"
PAYLOAD_SHA = "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"
SCENES = ("mixed_line_1", "mixed_line_7")


def timing_plan(usd):
    originals = {c["name"]: c for c in holdout_plan(usd, memory=True)}
    variants = [("control", {}), ("gyro0", {"base_ang_vel": 0})]
    variants += [(f"q{q}_qd{qd}", {"joint_pos": q, "joint_vel": qd})
                 for q, qd in product((0, 1), repeat=2)]
    cases = []
    for scene in SCENES:
        for variant, delays in variants:
            base = originals[scene]
            settings = dict(item.split("=", 1) for item in base["overrides"])
            for term, delay in delays.items():
                settings[f"env.observations.policy.{term}.params.delay_steps"] = (
                    f"[{delay},{delay}]"
                )
            cases.append(base | {
                "name": scene + "_" + variant, "parent_case": scene,
                "seconds": 30, "minimum_laps": 0, "changed_delays": delays,
                "overrides": [k + "=" + v for k, v in settings.items()],
            })
    return cases


def torch_rng_hashes(device):
    import torch

    return {name: hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
            for name, state in (("cpu", torch.get_rng_state()),
                                ("cuda", torch.cuda.get_rng_state(device)))}


def snapshot_feedback_initial(env, obs):
    """Reuse checked native snapshot; do not compute observations, step or draw RNG."""
    import torch

    from tools.probe_physics_impacts import snapshot_initial_state

    before = torch_rng_hashes(env.device)
    actor = obs["policy"].clone()
    domain, state, observation = snapshot_initial_state(env, obs)
    full_actor = actor.cpu().tolist()
    after = torch_rng_hashes(env.device)
    torch.testing.assert_close(actor, obs["policy"], atol=0, rtol=0)
    assert before == after
    result = {"domain": domain, "state": state,
              "observation": observation | {"full_actor": full_actor},
              "torch_rng_sha256": before, "snapshot_read_only_verified": True}
    json.dumps(result, allow_nan=False)
    return result


def compare_initial(control, variant, changed_delays):
    """Exact initial pairing except the named delay vectors; no future RNG claim."""
    left, right = (r.get("initial_state_audit") for r in (control, variant))
    required = {"domain", "state", "observation", "torch_rng_sha256",
                "snapshot_read_only_verified"}
    if any(not isinstance(r, dict) or not required <= r.keys() for r in (left, right)):
        raise ValueError("Missing initial pairing evidence")
    expected = copy.deepcopy(left["domain"])
    count = len(left["state"]["joint_pos"])
    for term, delay in changed_delays.items():
        if term not in ("base_ang_vel", "joint_pos", "joint_vel") or delay not in (0, 1):
            raise ValueError("Unsupported timing intervention")
        expected["measurement_delay_steps"][term] = [delay] * count
    return {
        "actual_domain_equal_except_named_delays": expected == right["domain"],
        "actual_initial_state_equal": left["state"] == right["state"],
        "full_initial_actor_observation_equal": left["observation"] == right["observation"],
        "initial_torch_rng_equal": left["torch_rng_sha256"] == right["torch_rng_sha256"],
        "snapshots_read_only": all(r["snapshot_read_only_verified"] is True
                                   for r in (left, right)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Unique safe experiment name required")
    parent_path = args.parent_manifest.resolve()
    if sha(parent_path) != PARENT_MANIFEST_SHA:
        raise ValueError("Only the completed exposed round50 audit is in scope")
    parent = json.loads(parent_path.read_text())
    checkpoint = Path(parent["candidate"])
    if sha(checkpoint) != CANDIDATE_SHA or parent["all_numeric_pass"] is not False:
        raise ValueError("Wrong candidate or parent audit")
    parent_cases = {c["name"]: c for c in parent["cases"]}
    parent_rows = {r["name"]: r for r in parent["results"]}
    parent_reports = {}
    for scene in SCENES:
        path = parent_path.parent / (scene + ".json")
        if sha(path) != parent_rows[scene]["report_sha256"]:
            raise ValueError("Parent report changed")
        parent_reports[scene] = json.loads(path.read_text())
    # Verify controls exactly match original configurations, except time and copied asset path.
    parent_usd = parent_path.parent / "frozen/outputs/robust_inputs/base_plus1kg.usd"
    for case in timing_plan(parent_usd):
        if not case["changed_delays"]:
            original = parent_cases[case["parent_case"]]
            for key in ("seed", "num_envs", "task", "overrides"):
                if case[key] != original[key]:
                    raise ValueError("Control differs from original case: " + key)
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    if sha(frozen / "outputs/robust_inputs/base_plus1kg.usd") != PAYLOAD_SHA:
        raise ValueError("Payload asset differs from the original audit")
    model = frozen / "outputs/robust_inputs/timing_candidate.pt"
    shutil.copy2(checkpoint, model)
    assert sha(model) == CANDIDATE_SHA
    shutil.copy2(parent_path, output / "parent_manifest.json")
    for scene in SCENES:
        shutil.copy2(parent_path.parent / (scene + ".json"), output / ("parent_" + scene + ".json"))
    plan = timing_plan(frozen / "outputs/robust_inputs/base_plus1kg.usd")
    manifest = {
        "status": "evaluating", "candidate": str(model), "candidate_sha256": CANDIDATE_SHA,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                                 text=True).strip(),
        "source_hashes": hashes, "parent_manifest_sha256": PARENT_MANIFEST_SHA,
        "cases": plan, "results": [], "accepted": False, "hardware_qualified": False,
        "scope": "Post-hoc EXPOSED3572/3578 development; twelve30s snippets, not full laps. "
        "No learning, qualification or seed claim. All original gates/report failures retained. "
        "Initial pairing only; no unmeasured claim of identical future RNG or trajectories.",
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    controls = {}
    try:
        for case in plan:
            report_path = output / (case["name"] + ".json")
            command = evaluation_command(sys.executable, case, model, report_path)
            command.append("--initial-state-audit")
            manifest.update(current_job=case["name"], current_command=command)
            save()
            with report_path.with_suffix(".log").open("x", encoding="utf-8") as log:
                subprocess.run(command, cwd=frozen, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(report_path.read_text())
            validate_report(case, report, model)
            scene = case["parent_case"]
            if not case["changed_delays"]:
                controls[scene] = report
            pairing = compare_initial(controls[scene], report, case["changed_delays"])
            original_domain = (
                controls[scene]["initial_domain"] == parent_reports[scene]["initial_domain"]
            )
            manifest["results"].append({
                "name": case["name"], "attempts": case["num_envs"],
                "survivors": report["survivors"], "report_sha256": sha(report_path),
                "pairing": pairing, "control_compact_domain_matches_parent": original_domain,
                "yaw_rmse_per_environment": [r["yaw_rate_rmse_rad_s"]
                                             for r in report["per_environment"]],
            })
            save()
        assert all(sha(frozen / name) == digest for name, digest in hashes.items())
        manifest.update(status="awaiting_analysis")
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
