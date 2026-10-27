"""Read-only terminal, all48 basic, and full512 auxiliary review. No simulation."""

# ruff: noqa: E402
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path("/home/up70/dog/doublefeet-rl-robust")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from tools.compare_auxiliary52 import validate_auxiliary
from tools.diagnose_robustness import validate_report
from tools.endpoint_checks import compare_endpoint_probes
from tools.lag_focus_checks import (
    compare_endpoint_lag_probes,
    compare_strict_control,
    compare_upper_gyro_probes,
    compare_upper_lag_probes,
)
from tools.refine_payload import policy_noise_overrides
from tools.train_payload import passed_starts, sha
from tools.train_robustness import training_setup

from doublefeet_rl.arena import SPEC
from doublefeet_rl.evaluation import line_failures, stage_failures

arm = sys.argv[1]
assert arm in ("a", "b")
profile = "soft_landing_matched_control" if arm == "a" else "soft_landing_small_step"
run = ROOT / "outputs" / f"robust62{arm}_{profile}_20261027"
parent = ROOT / "outputs/robust61_exploration03_small_step_20261027"


def read(p):
    return json.loads(Path(p).read_text())


m, pm = read(run / "manifest.json"), read(parent / "manifest.json")
assert m["status"] == "awaiting_analysis"
assert m["source_commit"] == "e76508fdca1398f6a6e796dd36fc4828cbeae4d8"
assert len(m["source_hashes"]) == 420
assert all(sha(Path(m["frozen_root"]) / p) == h for p, h in m["source_hashes"].items())
assert (
    sha(parent / "manifest.json")
    == m["parent_manifest_sha256"]
    == "fce7d1a8c42b6a3ea1084fd2cd4c460617983c25e2c208aa63589922a69260d5"
)
assert (
    sha(pm["candidate"])
    == m["resume_sha256"]
    == m["training_resume_sha256"]
    == "32cad65b81fff1414e64730375dceca8d28c2daaccdc09c6345e929c21b7e872"
)
assert m["resume_checkpoint"] == m["training_resume_checkpoint"]
assert sha(m["resume_checkpoint"]) == sha(pm["candidate"])
assert m["learning_rate_derivation"] is None
assert m["arguments"]["profile"] == profile
assert (
    m["arguments"]["iterations"] == 600
    and m["training_num_envs"] == 512
    and m["training_seed"] == 118
)
task = (
    "DoubleFeet-SupportYawMemoryWalk-v7" if arm == "a" else "DoubleFeet-SoftLandingMemoryWalk-v10"
)
assert m["training_task"] == task
assert sha(m["candidate"]) == m["candidate_sha256"]
assert not m["accepted"] and not m["hardware_qualified"]


def norm(overrides):
    key = "env.scene.robot.spawn.usd_path="
    assert sum(x.startswith(key) for x in overrides) == 1
    return [key + "PAYLOAD" if x.startswith(key) else x for x in overrides]


assert norm(m["training_overrides"]) == norm(pm["training_overrides"])
expected_seed, settings = training_setup(profile, Path("PAYLOAD"))
assert expected_seed == 118
assert norm(m["training_overrides"]) == norm([*settings, *policy_noise_overrides(2)])
assert [c | {"overrides": norm(c["overrides"])} for c in m["cases"]] == [
    c | {"overrides": norm(c["overrides"])} for c in pm["cases"]
]
assert "env.upper_gyro_lag_focus=True" in m["training_overrides"]
assert "env.rewards.core_clearance.weight=-7.0" in m["training_overrides"]

probes = []
for key, off_name, on_name, compare in (
    (
        "endpoint_probe_comparison",
        "probe_friction_curriculum.json",
        "probe_mu_endpoint.json",
        compare_endpoint_probes,
    ),
    (
        "upper_lag_probe_comparison",
        "probe_mu_endpoint.json",
        "probe_upper_mu_lag.json",
        compare_upper_lag_probes,
    ),
    (
        "endpoint_lag_probe_comparison",
        "probe_upper_mu_lag.json",
        "probe_endpoint_lag_rehearsal.json",
        compare_endpoint_lag_probes,
    ),
    (
        "upper_gyro_probe_comparison",
        "probe_endpoint_lag_rehearsal.json",
        "probe_upper_gyro_lag.json",
        compare_upper_gyro_probes,
    ),
):
    pair = m[key]
    assert sha(run / off_name) == pair["off_sha256"] and sha(run / on_name) == pair["on_sha256"]
    assert compare(read(run / off_name), read(run / on_name)) == {
        k: v for k, v in pair.items() if not k.endswith("_sha256")
    }
    probes.append(dict(name=key, result=pair))

lp = run / "probe_learning_rate.json"
lr = read(lp)
assert sha(lp) == m["learning_rate_probe_sha256"]
assert lr["accepted_preflight"] and lr["unchanged_checkpoint"]
assert lr["checkpoint_sha256"] == lr["source_sha256"] == m["resume_sha256"]
assert lr["configured_lr"] == 1.5e-5 and lr["schedule"] == "fixed"
assert all(v == 1.5e-5 for v in lr["loaded_group_lrs"])
assert all(
    lr[k]
    for k in (
        "same_observation_actor_outputs_exact",
        "native_actor_and_critic_weights_exact",
        "load_and_inference_rng_unchanged",
        "no_environment_step_or_optimizer_update",
    )
)
assert (
    lr["checkpoint_comparison"]["all_checkpoint_fields_equal"]
    and lr["native_optimizer_comparison"]["all_checkpoint_fields_equal"]
)
support = lr["support_yaw_audit"]
assert (
    support["native_core_clearance_weight"] == -7
    and support["extra_fraction"] == 0.1
    and support["lead_steps"] == 1
)
assert support["native_term_and_formula_verified"] and support["input_state_unchanged"]
audit = lr["exploration03_audit"]
assert audit == m["training_exploration"]
assert audit["effective_training_std"] == 0.03 and audit["stored_std_parameter"] == 0.04
assert (
    audit["configured_range"] == [0.03, 0.03]
    and audit["learn_std"] is False
    and audit["native_entries_checked"] == 5120
)
assert all(
    audit[k]
    for k in (
        "mean_parameters_unchanged",
        "input_mean_unchanged",
        "cache_restored",
        "no_sampling_or_environment_step",
    )
)
assert not any(
    audit[k] for k in ("checkpoint_derivation", "optimizer_reset", "changes_physical_randomization")
)
sp = run / "probe_soft_landing.json"
soft = read(sp)
assert sha(sp) == m["soft_landing_probe_sha256"]
assert m["soft_landing_probe_task"] == soft["task"] == "DoubleFeet-SoftLandingMemoryWalk-v10"
assert (soft["num_envs"], soft["policy_ticks"], soft["seed"]) == (512, 100, 3294)
assert soft["checkpoint_sha256"] == m["resume_sha256"]
assert all(
    soft[k]
    for k in (
        "accepted_preflight",
        "native_formula_all512x100_exact",
        "minimum_corner_geometry_matches_existing",
        "no_optimizer_update",
        "no_actor_input_or_action_modification",
    )
)
assert len(soft["per_tick"]) == 100 and [r["tick"] for r in soft["per_tick"]] == list(range(100))
assert len(soft["read_only_audits"]) == 3
for r in soft["read_only_audits"]:
    assert (
        r["native_formula_exact"]
        and r["read_only_verified"]
        and r["rng_unchanged"]
        and r["weight"] == -0.25
    )
if arm == "b":
    assert m["soft_landing_audit"] == lr["soft_landing_audit"]
    assert lr["soft_landing_audit"]["weight"] == -0.25
else:
    assert "soft_landing_audit" not in lr and "soft_landing_audit" not in m
assert not (run / "probe_yaw_change.json").exists()

resume = torch.load(m["resume_checkpoint"], map_location="cpu", weights_only=False)
candidate = torch.load(m["candidate"], map_location="cpu", weights_only=False)
assert resume["iter"] == 25766 and candidate["iter"] == 26365
changes = {}
for key in ("actor_state_dict", "critic_state_dict"):
    assert candidate[key].keys() == resume[key].keys()
    changes[key] = []
    for name, value in candidate[key].items():
        assert torch.isfinite(value).all()
        different = not torch.equal(value, resume[key][name])
        assert different == (name != "distribution.std_param")
        changes[key].append(
            dict(
                name=name,
                changed=different,
                max_abs_delta=float((value - resume[key][name]).abs().max()),
            )
        )
assert torch.equal(candidate["actor_state_dict"]["distribution.std_param"], torch.full((10,), 0.04))
opt, oldopt = candidate["optimizer_state_dict"], resume["optimizer_state_dict"]
assert opt["param_groups"] == oldopt["param_groups"]
assert all(g["lr"] == 1.5e-5 for g in opt["param_groups"])
assert opt["state"].keys() == oldopt["state"].keys() and len(opt["state"]) == 16
steps = {}
for k, state in opt["state"].items():
    assert state.keys() == oldopt["state"][k].keys()
    assert all(torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor))
    steps[str(k)] = int(state["step"] - oldopt["state"][k]["step"])
    assert steps[str(k)] == 12000

ip = run / "frozen/outputs/iterations" / run.name / "manifest.json"
inner = read(ip)
assert inner["status"] == "awaiting_analysis" and inner["checkpoint"] == m["candidate"]
assert inner["task"] == task and inner["eval_num_envs"] == 512
command = inner["command"]
for flag, value in (
    ("--max_iterations", "600"),
    ("--num_envs", "512"),
    ("--seed", "118"),
    ("--task", task),
    ("--checkpoint", m["resume_checkpoint"]),
):
    assert command[command.index(flag) + 1] == value
assert all(x in command for x in m["training_overrides"])
log = (run / "train.log").read_text(errors="replace")
updates = [int(v) for v in re.findall(r"Learning iteration\s+(\d+)/26366", log)]
assert updates == list(range(25766, 26366))
noise = [float(v) for v in re.findall(r"Mean action std:\s+([0-9.]+)", log)]
assert len(noise) == 600 and all(v == 0.03 for v in noise)
agent_path = Path(m["candidate"]).parent / "params/agent.yaml"
agent = agent_path.read_text()
assert re.search(r"std_range:\s+- 0\.03\s+- 0\.03", agent) and "learn_std: false" in agent
assert b"929 passed" in (run / "native_tests.log").read_bytes()
assert sha(run / "launch.sh") == (
    "2b73171810acc11d5fe5e79b2d03a6938f1805fd21a4d10fa57e235c232e8326"
    if arm == "a"
    else "12e6db0b5dfdb8f9cf66730719738069018d96a5698bcf190b02e04b64882a23"
)
rows = {v["name"]: v for v in m["results"]}
assert len(rows) == 5
before = read(run / "before_mixed_walk.json")
assert sha(run / "before_mixed_walk.json") == rows["before_mixed_walk"]["report_sha256"]
assert m["control_consistency"] == "strict_same_count_failures_and_actual_domain"
compare_strict_control(
    next(c for c in m["cases"] if c["name"] == "mixed_walk"),
    before,
    read(parent / "after_mixed_walk.json"),
)

formal = []
for case in m["cases"]:
    p = run / ("after_" + case["name"] + ".json")
    r, old = read(p), read(parent / p.name)
    assert sha(p) == rows["after_" + case["name"]]["report_sha256"]
    validate_report(case, r, Path(m["candidate"]))
    assert r.get("initial_domain") == old.get("initial_domain")
    assert [e["index"] for e in r["per_environment"]] == list(range(case["num_envs"]))
    key = "line_failures" if "LineFollow" in case["task"] else "stage_failures"
    pairs = []
    for e, previous in zip(r["per_environment"], old["per_environment"], strict=True):
        i = e["index"]
        args = dict(
            survived=not r["first_episode_failures"][i], seconds=r["first_episode_seconds"][i]
        )
        if e["stage_failures"] == ["no_samples"]:
            assert not args["survived"] and args["seconds"] <= 1.01
            assert e["line_failures"] == ["no_samples"]
        else:
            assert e["stage_failures"] == stage_failures(e, **args)
            if key == "line_failures":
                assert e[key] == line_failures(
                    e,
                    **args,
                    progress_m=r["forward_progress_m"][i],
                    lap_length=SPEC.centerline_length,
                )
        pairs.append(
            dict(
                env=i,
                parent=previous,
                candidate=e,
                parent_failures=previous[key],
                candidate_failures=e[key],
            )
        )
    assert (
        passed_starts(case, r)
        == rows["after_" + case["name"]]["passed"]
        == sum(not p["candidate_failures"] for p in pairs)
    )
    formal.append(
        dict(
            name=case["name"],
            report_sha256=sha(p),
            passed=passed_starts(case, r),
            attempts=case["num_envs"],
            survivors=r["survivors"],
            full_laps=r["full_laps"],
            all_pairs=pairs,
        )
    )
assert sum(c["attempts"] for c in formal) == 48

ap = ip.parent / "evaluation.json"
aux = read(ap)
case = dict(
    task=task,
    seed=218,
    num_envs=512,
    seconds=30,
    overrides=[x for x in inner["override"] if x.startswith("env.")],
)
count = validate_auxiliary(case, aux, m["candidate"])
failures = []
for e in aux["per_environment"]:
    if e["stage_failures"]:
        i = e["index"]
        domain = aux["initial_domain"]
        failures.append(
            dict(
                env=i,
                metrics=e,
                mu=domain["contact_mu"][i],
                mass=domain["base_mass_kg"][i],
                action_delay=domain["action_delay_steps"][i],
                measurement_delays={k: v[i] for k, v in domain["measurement_delay_steps"].items()},
            )
        )
assert not (ROOT / "outputs/robust_holdout_3600_claim.json").exists()
assert sha(m["candidate"]) == m["candidate_sha256"]
print(
    json.dumps(
        dict(
            arm=arm,
            run=run.name,
            manifest_sha256=sha(run / "manifest.json"),
            candidate_sha256=m["candidate_sha256"],
            source_files_verified=420,
            probes=probes,
            native_lr_probe_sha256=sha(lp),
            soft_landing_probe_sha256=sha(sp),
            soft_landing_preflight=soft,
            training_effective_std=0.03,
            stored_std=0.04,
            native_exploration=audit,
            training_updates=600,
            source_iteration=25766,
            final_iteration=26365,
            train_log_sha256=sha(run / "train.log"),
            inner_manifest_sha256=sha(ip),
            agent_sha256=sha(agent_path),
            model_changes=changes,
            adam_step_increments=steps,
            basic48=formal,
            formal_passed=sum(c["passed"] for c in formal),
            auxiliary218=dict(
                report_sha256=sha(ap),
                passed=count,
                attempts=512,
                survivors=aux["survivors"],
                failures=failures,
                full_domain=aux["initial_domain"],
                all_records=aux["per_environment"],
            ),
            independent3600_unconsumed=True,
            no_simulation=True,
            no_checkpoint_write=True,
            accepted=False,
            hardware_qualified=False,
        )
    )
)
