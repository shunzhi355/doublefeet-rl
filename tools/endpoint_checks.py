"""Fail-closed native comparison for training-only lower-friction endpoint rehearsal."""


def compare_endpoint_probes(off, on):
    if off.get("mu_endpoint_focus") is not False or on.get("mu_endpoint_focus") is not True:
        raise ValueError("Require endpoint OFF/ON probes")
    unchanged = (
        "task", "num_envs", "mu_range", "mu_split", "lower_mu_cohort", "nominal_fraction",
        "nominal_cohort", "loaded_base_masses_kg", "solver_body_masses_kg",
        "actuator_parameters", "actor_shape", "critic_shape", "rng_sha256", "delay_steps",
        "imu_action_lag_focus", "imu_action_lag_focus_cohort", "sampled_delta_v",
    )
    if any(k not in off or k not in on or off[k] != on[k] for k in unchanged):
        raise ValueError("Endpoint changed another domain, shape or random stream")
    if any(not r.get(k) for r in (off, on) for k in (
            "accepted_preflight", "contact_mu_pass", "solver_mass_pass", "impulse_pass")):
        raise ValueError("Native preflight is incomplete")
    n = on["num_envs"]
    if (n != 512 or on["actor_shape"] != [n, 270] or on["critic_shape"] != [n, 47]
            or on["nominal_fraction"] != .25 or on["mu_range"] != [.65, 1.1]
            or on["mu_split"] != .8 or on["imu_action_lag_focus"] is not False
            or on["imu_action_lag_focus_cohort"] is not None
            or off.get("endpoint_mu_cohort") is not None or off.get("pre_endpoint_mu") is not None
            or not isinstance(on["rng_sha256"], dict)
            or set(on["rng_sha256"]) != {"cpu", "cuda"}
            or any(not isinstance(h, str) or len(h) != 64
                   or any(c not in "0123456789abcdef" for c in h)
                   for h in on["rng_sha256"].values())):
        raise ValueError("Missing exact512env native comparison evidence")
    nominal, lower, endpoint = (on[k] for k in (
        "nominal_cohort", "lower_mu_cohort", "endpoint_mu_cohort"))
    if any(len(v) != n or any(type(x) is not bool for x in v)
           for v in (nominal, lower, endpoint)):
        raise ValueError("Invalid full cohort masks")
    if (nominal != [i < 128 for i in range(n)]
            or lower != [128 <= i < 320 for i in range(n)]
            or endpoint != [128 <= i < 320 and i % 2 == 0 for i in range(n)]):
        raise ValueError("Endpoint must be the interleaved96lower IDs, excluding nominal")
    if (len(off["sampled_mu"]) != n or len(on["sampled_mu"]) != n
            or on["pre_endpoint_mu"] != off["sampled_mu"]):
        raise ValueError("Endpoint must preserve every original premapping sample")
    for i, (a, b) in enumerate(zip(off["sampled_mu"], on["sampled_mu"], strict=True)):
        if endpoint[i]:
            if abs(b - .65) > 1e-7:
                raise ValueError("Focused material is not the low endpoint")
        elif a != b:
            raise ValueError("Endpoint changed a nonfocused material sample")
    for r in (off, on):
        if (set(r["delay_steps"]) != {"action", "gyro", "gravity", "q", "qd"}
                or any(len(row) != n or any(type(v) is not int or v not in (0, 1) for v in row)
                       or any(row[:128]) for row in r["delay_steps"].values())):
            raise ValueError("Missing full original independent delay channels")
        if set(r["contact_world_ids"]) != set(range(n)):
            raise ValueError("Not every environment produced native contacts")
        if (len(r["contact_world_ids"]) != len(r["contact_friction"])
                or any(len(row) < 2 or any(abs(v - r["sampled_mu"][i]) > 1e-6
                                           for v in row[:2])
                       for i, row in zip(r["contact_world_ids"], r["contact_friction"],
                                         strict=True))):
            raise ValueError("Actual native contacts do not match sampled materials")
    return {"accepted_preflight": True, "endpoint_envs": 96, "mixed_envs": 384,
            "other_domain_delays_and_rng_equal": True,
            "original_friction_draws_preserved": True, "hardware_qualified": False}
