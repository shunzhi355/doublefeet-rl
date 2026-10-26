"""Fail-closed preflight comparisons for the opt-in joint-lag curriculum."""

from tools.train_payload import passed_starts


def compare_lag_focus_probes(off, on):
    """Compare recorded native domains and pre-override draws, not just ranges."""
    if off.get("imu_action_lag_focus") is not False or on.get("imu_action_lag_focus") is not True:
        raise ValueError("Require an explicit focus-off/on probe pair")
    unchanged = (
        "task", "num_envs", "mu_range", "mu_split", "sampled_mu", "lower_mu_cohort",
        "nominal_fraction", "nominal_cohort", "loaded_base_masses_kg", "solver_body_masses_kg",
        "actuator_parameters", "actor_shape", "critic_shape", "rng_sha256",
    )
    if any(key not in off or key not in on or off[key] != on[key] for key in unchanged):
        raise ValueError("Focus probe changed domain, observation shape or random stream")
    if any(not r.get(k) for r in (off, on) for k in (
            "accepted_preflight", "contact_mu_pass", "solver_mass_pass", "impulse_pass")):
        raise ValueError("Native physics preflight is incomplete")
    count = on["num_envs"]
    if (on["actor_shape"] != [count, 270] or on["critic_shape"] != [count, 47]
            or len(on["sampled_mu"]) != count or len(on["loaded_base_masses_kg"]) != count
            or off.get("imu_action_lag_focus_cohort") is not None
            or not isinstance(on["rng_sha256"], dict)
            or set(on["rng_sha256"]) != {"cpu", "cuda"}
            or any(not isinstance(h, str) or len(h) != 64
                   or any(c not in "0123456789abcdef" for c in h)
                   for h in on["rng_sha256"].values())):
        raise ValueError("Missing observation/domain/random-stream evidence")
    nominal, focus = on["nominal_cohort"], on["imu_action_lag_focus_cohort"]
    if (len(nominal) != count or len(focus) != count
            or any(type(v) is not bool for v in [*nominal, *focus])):
        raise ValueError("Missing full boolean nominal/focus masks")
    mixed = [i for i, flag in enumerate(nominal) if not flag]
    expected_ids = set(mixed[::2][:len(mixed) // 2])
    if focus != [i in expected_ids for i in range(count)] or len(expected_ids) == 0:
        raise ValueError("Focus mask is not an interleaved half of the mixed cohort")
    for channel in ("action", "gyro", "gravity", "q", "qd"):
        raw = on["pre_focus_delay_steps"][channel]
        if len(raw) != count or any(type(v) is not int or v not in (0, 1) for v in raw):
            raise ValueError("Invalid pre-focus delay draws")
        before = [0 if n else v for n, v in zip(nominal, raw, strict=True)]
        after = [0 if nominal[i] else 1 if focus[i] and channel in ("action", "gyro", "gravity")
                 else raw[i] for i in range(count)]
        if (off["delay_steps"][channel] != before or on["delay_steps"][channel] != after):
            raise ValueError("Focus changed original draws or a nonselected channel/environment")
    return {"accepted_preflight": True, "mixed_envs": len(mixed),
            "focus_envs": len(expected_ids), "domain_and_rng_equal": True,
            "q_qd_samples_preserved": True, "hardware_qualified": False}


def compare_strict_control(case, before, reference):
    """No count-only laundering: same actual domain and per-start failure signature."""
    if (not before.get("initial_domain") or not reference.get("initial_domain")
            or before["initial_domain"] != reference["initial_domain"]):
        raise ValueError("Strict continuation requires the same recorded initial domain")

    def signature(report):
        rows = report["per_environment"]
        if sorted(e["index"] for e in rows) != list(range(case["num_envs"])):
            raise ValueError("Strict control requires every start exactly once")
        return sorted((e["index"], tuple(e["stage_failures"])) for e in rows)

    if (passed_starts(case, before) != passed_starts(case, reference)
            or signature(before) != signature(reference)
            or before["first_episode_failures"] != reference["first_episode_failures"]
            or before["first_episode_seconds"] != reference["first_episode_seconds"]):
        raise ValueError("Strict control did not reproduce the parent start/failure signature")

