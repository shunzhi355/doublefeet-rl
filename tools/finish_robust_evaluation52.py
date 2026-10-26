"""Finish only round52 evaluations after auxiliary16env initialization failed.

Never trains, rewrites original error manifests, or claims acceptance. The selected
model is the hash-checked final600-update endpoint, not a newly selected checkpoint.
"""

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tools.diagnose_robustness import validate_report
from tools.lag_focus_checks import compare_strict_control
from tools.train_payload import passed_starts, sha
from tools.train_robustness import freeze_source

SOURCE = "a24f3fb6df4c3b76e8bf791bccbda40be314fb3e"
OUTER_SHA = "da96e51d18e757603cf6c78a689a532db27062db91525c97db821097029bebf1"
INNER_SHA = "634171ecda00dcf09aa095c0a2139842d86773342cb8db9f54769cb732cd5c1d"
LOG_SHA = "42142bd36841f0f2365befe6856aa6698f86af5de88c7436a2cfc32d19939aee"
MODEL_SHA = "b6a76256105be0920afa69f40034d4b111c9b1d2d29aa64ec81c021254547a73"


def repair_plan(original, usd):
    """Only auxiliary count changes. Formal cases remain exactly the original48."""
    expected = [("mixed_walk", 16, 30, 3301), ("nominal_walk", 16, 30, 3302),
                ("mixed_line", 8, 150, 3311), ("nominal_line", 8, 150, 3312)]
    if [(c["name"], c["num_envs"], c["seconds"], c["seed"])
            for c in original["cases"]] != expected:
        raise ValueError("Require all original four formal cases")

    def replace_asset(settings):
        return [s.split("=", 1)[0] + "=" + str(usd)
                if s.startswith("env.scene.robot.spawn.usd_path=") else s for s in settings]

    formal = copy.deepcopy(original["cases"])
    for c in formal:
        if any("focus" in s for s in c["overrides"]):
            raise ValueError("Formal cases must keep focus OFF")
        c["overrides"] = replace_asset(c["overrides"])
    smoke = dict(name="auxiliary_training_domain_smoke", task=original["training_task"],
                 seed=212, num_envs=512, seconds=30,
                 overrides=replace_asset([s for s in original["training_overrides"]
                                          if s.startswith("env.")]))
    if "env.upper_gyro_lag_half_focus=True" not in smoke["overrides"]:
        raise ValueError("Missing original half-focus curriculum")
    return smoke, formal


def evaluation_command(python, case, model, output, *, noise):
    command = [python, "-u", "-m", "tools.evaluate_policy", "--task", case["task"],
               "--checkpoint", str(model), "--seconds", str(case["seconds"]),
               "--num-envs", str(case["num_envs"]), "--seed", str(case["seed"]),
               "--output", str(output)]
    if noise:
        command.append("--observation-noise")
    return command + [arg for item in case["overrides"] for arg in ("--override", item)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Fresh safe name required")
    root = Path(__file__).resolve().parents[1]
    original_run = root / "outputs/robust52_half_gyro_small_step_20261026"
    original_path = original_run / "manifest.json"
    inner_path = original_run / "frozen/outputs/iterations" / original_run.name / "manifest.json"
    log_path = original_run / "train.log"
    assert sha(original_path) == OUTER_SHA and sha(inner_path) == INNER_SHA
    assert sha(log_path) == LOG_SHA
    original, inner = (json.loads(p.read_text()) for p in (original_path, inner_path))
    assert original["status"] == inner["status"] == "error"
    assert original["source_commit"] == SOURCE and original["current_job"] == "train"
    assert not original.get("candidate") and not any(original_run.glob("after_*.json"))
    old_frozen = Path(original["frozen_root"])
    assert all(sha(old_frozen / p) == h for p, h in original["source_hashes"].items())
    model = Path(inner["checkpoint"])
    assert model.is_relative_to(original_run) and sha(model) == MODEL_SHA
    log = log_path.read_text(errors="replace")
    assert [int(n) for n in re.findall(r"Learning iteration\s+(\d+)/23371", log)] == list(
        range(22771, 23371)
    )
    assert "Half upper gyro focus requires an upper cohort divisible by four" in log
    assert not (inner_path.parent / "evaluation.json").exists()
    import torch

    checkpoint = torch.load(model, map_location="cpu", weights_only=False)
    assert checkpoint["iter"] == 23370
    assert all(g["lr"] == 1.5e-5 for g in checkpoint["optimizer_state_dict"]["param_groups"])
    assert all(torch.isfinite(t).all() for key in ("actor_state_dict", "critic_state_dict")
               for t in checkpoint[key].values())
    assert len(original["results"]) == 1
    before_row = original["results"][0]
    assert before_row["name"] == "before_mixed_walk" and before_row["passed"] == 16
    before_path = original_run / "before_mixed_walk.json"
    assert sha(before_path) == before_row["report_sha256"]
    parent_path = root / "outputs/robust51_upper_gyro_small_step_20261026/manifest.json"
    assert sha(parent_path) == original["parent_manifest_sha256"]
    parent = json.loads(parent_path.read_text())
    reference = parent_path.parent / "after_mixed_walk.json"
    assert sha(reference) == next(r["report_sha256"] for r in parent["results"]
                                  if r["name"] == "after_mixed_walk")
    compare_strict_control(original["cases"][0], json.loads(before_path.read_text()),
                           json.loads(reference.read_text()))
    output = root / "outputs" / args.name
    output.mkdir(parents=True, exist_ok=False)
    frozen, hashes, environment = freeze_source(root, output)
    # No task, reward, observation, physics, evaluator or gate changes are allowed.
    unchanged = {p: h for p, h in original["source_hashes"].items()
                 if p.startswith(("src/", "tools/")) and p not in (
                     "tools/train_iteration.py", "tools/train_robustness.py",
                     "tools/archive_experiment.py")}
    assert all(sha(frozen / p) == h for p, h in unchanged.items())
    candidate = frozen / "outputs/robust_inputs/evaluation_candidate.pt"
    shutil.copy2(model, candidate)
    assert sha(candidate) == MODEL_SHA
    for source, name in [(original_path, "original_error_manifest.json"),
                         (inner_path, "original_inner_error_manifest.json"),
                         (original_run / "before_mixed_walk.json", "before_mixed_walk.json"),
                         (original_run / "parent_manifest.json", "parent_manifest.json")]:
        shutil.copy2(source, output / name)
    smoke, formal = repair_plan(original, frozen / "outputs/robust_inputs/base_plus1kg.usd")
    manifest = dict(status="evaluating", source_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(), source_hashes=hashes,
        training_source_commit=SOURCE, training_manifest_sha256=OUTER_SHA,
        training_inner_manifest_sha256=INNER_SHA, training_log_sha256=LOG_SHA,
        original_training_run=str(original_run), original_checkpoint=str(model),
        candidate=str(candidate), candidate_sha256=MODEL_SHA, cases=formal,
        observation_contract="v5_requested_action_memory_270",
        training_updates_verified=600, final_optimizer_lr_verified=1.5e-5,
        parent_manifest_sha256=original["parent_manifest_sha256"],
        results=[r for r in original["results"] if r["name"] == "before_mixed_walk"],
        auxiliary_case=smoke, auxiliary_result=None,
        formal_code_hashes_unchanged=unchanged, no_additional_training=True,
        original_error_preserved=True, accepted=False, hardware_qualified=False,
        recovery_enabled=False,
        scope="Evaluation-only repair: auxiliary count16->512 preserves exact training cohort. "
              "Auxiliary seed212/noiseOFF remains diagnostic only. Original formal48 cases, "
              "seeds/noiseON/focusOFF/ranges/gates unchanged. No PPO, no new seed-block claim.")

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for is_smoke, case in [(True, smoke), *[(False, c) for c in formal]]:
            name = case["name"] if is_smoke else "after_" + case["name"]
            path = output / (name + ".json")
            command = evaluation_command(sys.executable, case, candidate, path, noise=not is_smoke)
            manifest.update(current_job=name, current_command=command)
            save()
            with path.with_suffix(".log").open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=frozen, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            report = json.loads(path.read_text())
            assert report["observations_corruption"] is (not is_smoke)
            assert report["task"] == case["task"] and report["seed"] == case["seed"]
            assert report["num_envs"] == case["num_envs"]
            assert report["requested_seconds"] == case["seconds"]
            assert report["checkpoint"] == str(candidate)
            assert report["overrides"] == case["overrides"]
            assert report["policy_deterministic"]
            if not is_smoke:
                validate_report(case, report, candidate)
            row = dict(name=name, report_sha256=sha(path), passed=passed_starts(case, report),
                       attempts=case["num_envs"])
            if is_smoke:
                manifest["auxiliary_result"] = row
            else:
                manifest["results"].append(row)
            save()
        assert sha(original_path) == OUTER_SHA and sha(inner_path) == INNER_SHA
        assert sha(log_path) == LOG_SHA and sha(model) == sha(candidate) == MODEL_SHA
        assert all(sha(old_frozen / p) == h for p, h in original["source_hashes"].items())
        assert all(sha(frozen / p) == h for p, h in hashes.items())
        manifest["status"] = "awaiting_analysis"
        save()
    except Exception as exc:
        manifest.update(status="error", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
