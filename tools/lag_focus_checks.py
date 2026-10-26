"""Fail-closed preflight comparisons for the opt-in joint-lag curriculum."""

import math
from collections import Counter

from tools.train_payload import passed_starts


def compare_lag_focus_probes(off, on):
    """Compare recorded native domains and pre-override draws, not just ranges."""
    if off.get("imu_action_lag_focus") is not False or on.get("imu_action_lag_focus") is not True:
        raise ValueError("Require an explicit focus-off/on probe pair")
    upper_only = on.get("imu_action_lag_upper_only", False)
    if type(upper_only) is not bool or off.get("imu_action_lag_upper_only", False) is not False:
        raise ValueError("Require explicit valid upper-only selection and focus-off control")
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
    eligible = mixed[len(mixed) // 2:] if upper_only else mixed
    expected_ids = set(eligible[::2][:len(eligible) // 2])
    if focus != [i in expected_ids for i in range(count)] or len(expected_ids) == 0:
        raise ValueError("Focus mask is not an interleaved half of the selected cohort")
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


def compare_upper_lag_probes(off, on):
    """Endpoint-on pair: only96upper mixed environments receive joint action/IMUlag."""
    if (off.get("imu_action_lag_upper_only") is not False
            or on.get("imu_action_lag_upper_only") is not True
            or any(r.get("mu_endpoint_focus") is not True for r in (off, on))):
        raise ValueError("Require endpoint-on upper-lag OFF/ON comparison")
    result = compare_lag_focus_probes(off, on)
    equal = ("mu_endpoint_focus", "endpoint_mu_cohort", "pre_endpoint_mu", "sampled_delta_v")
    if any(k not in off or k not in on or off[k] != on[k] for k in equal):
        raise ValueError("Upper-only focus changed endpoint material or impulse draws")
    if (on["num_envs"] != 512 or on["nominal_fraction"] != .25
            or on["mu_range"] != [.65, 1.1] or on["mu_split"] != .8
            or on["nominal_cohort"] != [i < 128 for i in range(512)]
            or on["lower_mu_cohort"] != [128 <= i < 320 for i in range(512)]
            or on["endpoint_mu_cohort"] != [128 <= i < 320 and i % 2 == 0 for i in range(512)]
            or on["imu_action_lag_focus_cohort"] != [i >= 320 and i % 2 == 0 for i in range(512)]):
        raise ValueError("Missing exact96upper-only focus and retained endpoint bands")
    for r in (off, on):
        if (set(r["contact_world_ids"]) != set(range(512))
                or len(r["contact_world_ids"]) != len(r["contact_friction"])
                or any(len(row) < 2 or any(abs(v - r["sampled_mu"][i]) > 1e-6
                                           for v in row[:2])
                       for i, row in zip(r["contact_world_ids"], r["contact_friction"],
                                         strict=True))):
            raise ValueError("Upper-lag native contacts do not match actual materials")
    return result | {"upper_only": True, "lower_and_endpoint_delay_samples_preserved": True}


def compare_endpoint_lag_probes(off, on):
    """Keep48upper96 and all native draws; add only32low endpoint action/IMUlags."""
    if (off.get("endpoint_imu_action_lag_focus") is not False
            or on.get("endpoint_imu_action_lag_focus") is not True
            or off.get("endpoint_lag_cohort") is not None
            or any(r.get(k) is not True for r in (off, on) for k in (
                "imu_action_lag_focus", "imu_action_lag_upper_only", "mu_endpoint_focus",
                "accepted_preflight", "contact_mu_pass", "solver_mass_pass", "impulse_pass"))):
        raise ValueError("Require reviewed upper-focusON endpoint-rehearsalOFF/ON native probes")
    unchanged = (
        "task", "num_envs", "mu_range", "mu_split", "sampled_mu", "lower_mu_cohort",
        "nominal_fraction", "nominal_cohort", "loaded_base_masses_kg", "solver_body_masses_kg",
        "actuator_parameters", "actor_shape", "critic_shape", "rng_sha256",
        "endpoint_mu_cohort", "pre_endpoint_mu", "sampled_delta_v",
        "imu_action_lag_focus_cohort", "pre_focus_delay_steps",
    )
    if any(k not in off or k not in on or off[k] != on[k] for k in unchanged):
        raise ValueError("Endpoint rehearsal changed domain, original draws or random stream")
    count = on["num_envs"]
    nominal = [i < 128 for i in range(512)]
    upper = [i >= 320 and i % 2 == 0 for i in range(512)]
    endpoint_lag = [i in range(128, 320, 6) for i in range(512)]
    if (count != 512 or on["actor_shape"] != [512, 270] or on["critic_shape"] != [512, 47]
            or on["nominal_fraction"] != .25 or on["mu_range"] != [.65, 1.1]
            or on["mu_split"] != .8 or on["nominal_cohort"] != nominal
            or on["lower_mu_cohort"] != [128 <= i < 320 for i in range(512)]
            or on["endpoint_mu_cohort"] != [128 <= i < 320 and i % 2 == 0 for i in range(512)]
            or on["imu_action_lag_focus_cohort"] != upper
            or on["endpoint_lag_cohort"] != endpoint_lag
            or len(on["sampled_mu"]) != 512 or len(on["loaded_base_masses_kg"]) != 512
            or any(type(v) is not bool for k in ("nominal_cohort", "lower_mu_cohort",
                       "endpoint_mu_cohort", "imu_action_lag_focus_cohort", "endpoint_lag_cohort")
                   for v in on[k])):
        raise ValueError("Missing exact upper96 plus endpoint32 cohorts and native domain")
    rng = on["rng_sha256"]
    if (not isinstance(rng, dict) or set(rng) != {"cpu", "cuda"}
            or any(not isinstance(h, str) or len(h) != 64
                   or any(c not in "0123456789abcdef" for c in h) for h in rng.values())):
        raise ValueError("Missing CPU/CUDA random-stream evidence")
    for channel in ("action", "gyro", "gravity", "q", "qd"):
        raw = on["pre_focus_delay_steps"][channel]
        if len(raw) != count or any(type(v) is not int or v not in (0, 1) for v in raw):
            raise ValueError("Invalid original delay draws")
        for report, extra in ((off, False), (on, True)):
            mask = [upper[i] or (extra and endpoint_lag[i]) for i in range(count)]
            expected = [0 if nominal[i] else
                        1 if mask[i] and channel in ("action", "gyro", "gravity") else raw[i]
                        for i in range(count)]
            if report["delay_steps"][channel] != expected:
                raise ValueError("Endpoint rehearsal changed a nonselected sample/channel")
    for r in (off, on):
        if (r.get("action_delay_steps") != r["delay_steps"]["action"]
                or set(r["contact_world_ids"]) != set(range(512))
                or len(r["contact_world_ids"]) != len(r["contact_friction"])
                or any(len(row) < 2 or any(not math.isfinite(v)
                                           or abs(v - r["sampled_mu"][i]) > 1e-6
                                           for v in row[:2])
                       for i, row in zip(r["contact_world_ids"], r["contact_friction"],
                                         strict=True))):
            raise ValueError("Endpoint rehearsal native contacts/action alias inconsistent")
    return {"accepted_preflight": True, "upper_focus_envs": 96, "endpoint_focus_envs": 32,
            "combined_focus_envs": 128, "domain_and_rng_equal": True,
            "original_delay_draws_equal": True, "q_qd_samples_preserved": True,
            "nonselected_delay_samples_preserved": True, "hardware_qualified": False}


def compare_upper_gyro_probes(off, on):
    """Add96,48 or72 upper gyro-lag IDs; preserve all other sampled channels."""
    half = on.get("upper_gyro_lag_half_focus", False)
    three_quarter = on.get("upper_gyro_lag_three_quarter_focus", False)
    if (type(three_quarter) is not bool
            or off.get("upper_gyro_lag_three_quarter_focus", False) is not False
            or (half and three_quarter)):
        raise ValueError("Require explicit mutually exclusive fractional gyro focus")
    if type(half) is not bool or off.get("upper_gyro_lag_half_focus", False) is not False:
        raise ValueError("Require explicit valid half-focus mode and unchanged base control")
    if (off.get("upper_gyro_lag_focus") is not False
            or on.get("upper_gyro_lag_focus") is not True
            or off.get("upper_gyro_lag_cohort") is not None
            or any(r.get(k) is not True for r in (off, on) for k in (
                "imu_action_lag_focus", "imu_action_lag_upper_only", "mu_endpoint_focus",
                "endpoint_imu_action_lag_focus", "accepted_preflight", "contact_mu_pass",
                "solver_mass_pass", "impulse_pass"))):
        raise ValueError("Require complete endpoint-lag base and upper-gyroOFF/ON native pair")
    unchanged = (
        "task", "num_envs", "mu_range", "mu_split", "sampled_mu", "lower_mu_cohort",
        "nominal_fraction", "nominal_cohort", "loaded_base_masses_kg", "solver_body_masses_kg",
        "actuator_parameters", "actor_shape", "critic_shape", "rng_sha256",
        "endpoint_mu_cohort", "pre_endpoint_mu", "sampled_delta_v",
        "imu_action_lag_focus_cohort", "endpoint_lag_cohort", "pre_focus_delay_steps",
    )
    if any(k not in off or k not in on or off[k] != on[k] for k in unchanged):
        raise ValueError("Upper gyro focus changed domain, original draws or random stream")
    nominal = [i < 128 for i in range(512)]
    upper = [i >= 320 and i % 2 == 0 for i in range(512)]
    endpoint = [i in range(128, 320, 6) for i in range(512)]
    gyro = [i >= 320 and i % (4 if half else 2) == 1 for i in range(512)]
    if three_quarter:
        gyro = [v and i % 8 != 7 for i, v in enumerate(gyro)]
    if (on["num_envs"] != 512 or on["actor_shape"] != [512, 270]
            or on["critic_shape"] != [512, 47] or on["nominal_fraction"] != .25
            or on["mu_range"] != [.65, 1.1] or on["mu_split"] != .8
            or on["nominal_cohort"] != nominal
            or on["imu_action_lag_focus_cohort"] != upper
            or on["endpoint_lag_cohort"] != endpoint
            or on["upper_gyro_lag_cohort"] != gyro
            or any(type(v) is not bool for k in ("nominal_cohort",
                       "imu_action_lag_focus_cohort", "endpoint_lag_cohort",
                       "upper_gyro_lag_cohort")
                   for v in on[k])):
        raise ValueError("Missing exact512-cohort evidence for selected upper gyro IDs")
    rng = on["rng_sha256"]
    if (not isinstance(rng, dict) or set(rng) != {"cpu", "cuda"}
            or any(not isinstance(h, str) or len(h) != 64
                   or any(c not in "0123456789abcdef" for c in h) for h in rng.values())):
        raise ValueError("Missing CPU/CUDA random-stream evidence")
    for channel in ("action", "gyro", "gravity", "q", "qd"):
        raw = on["pre_focus_delay_steps"][channel]
        if len(raw) != 512 or any(type(v) is not int or v not in (0, 1) for v in raw):
            raise ValueError("Invalid original delay draws")
        expected = [0 if nominal[i] else
                    1 if (upper[i] or endpoint[i]) and channel in ("action", "gyro", "gravity")
                    else raw[i] for i in range(512)]
        if off["delay_steps"][channel] != expected:
            raise ValueError("Upper gyro control changed the original base curriculum")
        if channel == "gyro":
            expected = [1 if gyro[i] else v for i, v in enumerate(expected)]
        if on["delay_steps"][channel] != expected:
            raise ValueError("Upper gyro changed a nonselected sample/channel")
    for r in (off, on):
        if (r.get("action_delay_steps") != r["delay_steps"]["action"]
                or set(r["contact_world_ids"]) != set(range(512))
                or len(r["contact_world_ids"]) != len(r["contact_friction"])
                or any(len(row) < 2 or any(not math.isfinite(v)
                                           or abs(v - r["sampled_mu"][i]) > 1e-6
                                           for v in row[:2])
                       for i, row in zip(r["contact_world_ids"], r["contact_friction"],
                                         strict=True))):
            raise ValueError("Upper gyro native contact/action alias inconsistent")
    return {"accepted_preflight": True,
            "extra_gyro_focus_envs": 72 if three_quarter else 48 if half else 96,
            "domain_and_rng_equal": True, "original_delay_draws_equal": True,
            "action_gravity_q_qd_preserved": True,
            "old_upper96_and_low_endpoint32_focus_preserved": True,
            "nonselected_gyro_samples_preserved": True, "hardware_qualified": False}


def compare_half_gyro_replay(reference, replay):
    """Check native meaning, retaining contact multiplicity but not GPU row order.

    Only contact-array order and measured impulse subtraction are non-bitwise.
    Sampled impulses, domains, delay draws and CPU/CUDA RNG remain exactly equal.
    The impulse bound is the existing native probe's absolute1e-5 check (without
    its additional relative tolerance), not a walking/qualification relaxation.
    """
    if any(r.get("upper_gyro_lag_half_focus") is not True
           or r.get("upper_gyro_lag_three_quarter_focus", False) is not False
           or r.get("accepted_preflight") is not True or r.get("num_envs") != 512
           for r in (reference, replay)):
        raise ValueError("Require valid512-env half-mode native reports")
    nonbitwise = {"contact_world_ids", "contact_geom_ids", "contact_friction", "actual_delta_v"}
    required = nonbitwise | {"contact_count", "sampled_mu", "sampled_delta_v",
                             "nominal_cohort", "contact_mu_pass", "solver_mass_pass",
                             "impulse_pass", "rng_sha256", "loaded_base_masses_kg",
                             "solver_body_masses_kg", "actuator_parameters", "delay_steps",
                             "pre_focus_delay_steps", "actor_shape", "critic_shape"}
    if (set(replay) - set(reference) - {"upper_gyro_lag_three_quarter_focus"}
            or any(not required <= set(r) for r in (reference, replay))
            or any(k not in replay or (k not in nonbitwise and replay[k] != v)
                   for k, v in reference.items())):
        raise ValueError("Historical half-mode native evidence changed")
    contacts, residuals = [], []
    for r in (reference, replay):
        if (any(r[k] is not True for k in ("contact_mu_pass", "solver_mass_pass", "impulse_pass"))
                or r["nominal_cohort"] != [i < 128 for i in range(512)]
                or len(r["sampled_mu"]) != 512
                or any(not math.isfinite(v) for v in r["sampled_mu"])):
            raise ValueError("Historical native physics evidence is incomplete")
        count = r["contact_count"]
        if (type(count) is not int or count <= 0
                or any(len(r[k]) != count for k in nonbitwise - {"actual_delta_v"})
                or any(type(i) is not int or not 0 <= i < 512 for i in r["contact_world_ids"])
                or set(r["contact_world_ids"]) != set(range(512))):
            raise ValueError("Historical native contact identities/count are incomplete")
        records = []
        for world, geom, friction in zip(r["contact_world_ids"], r["contact_geom_ids"],
                                         r["contact_friction"], strict=True):
            if (len(geom) != 2 or any(type(g) is not int or g < 0 for g in geom)
                    or len(friction) != 5
                    or any(not math.isfinite(v) or v < 0 for v in friction)
                    or any(abs(v - r["sampled_mu"][world]) > 1e-6 for v in friction[:2])):
                raise ValueError("Historical native contact geometry/material is invalid")
            records.append((world, tuple(geom), tuple(friction)))
        contacts.append(Counter(records))
        if any(len(r[k]) != 512 or any(len(row) != 6 for row in r[k])
               for k in ("sampled_delta_v", "actual_delta_v")):
            raise ValueError("Historical impulse requires complete512x6 evidence")
        errors = []
        for i, (sample, actual) in enumerate(zip(r["sampled_delta_v"], r["actual_delta_v"],
                                                strict=True)):
            for expected, measured in zip(sample, actual, strict=True):
                if (not math.isfinite(expected) or not math.isfinite(measured)
                        or abs(expected - measured) > 1e-5
                        or (expected == 0 and measured != 0)
                        or (r["nominal_cohort"][i] and (expected != 0 or measured != 0))):
                    raise ValueError("Historical native impulse does not match its exact draw")
                errors.append(abs(expected - measured))
        residuals.append(max(errors))
    if contacts[0] != contacts[1]:
        raise ValueError("Historical native contact multiset changed")
    delta_difference = max(abs(a - b)
                           for x, y in zip(reference["actual_delta_v"], replay["actual_delta_v"],
                                           strict=True) for a, b in zip(x, y, strict=True))
    return {"accepted_preflight": True, "all_historical_nonvolatile_fields_equal": True,
            "contact_record_multiset_exact": True,
            "contact_order_equal": all(reference[k] == replay[k]
                                       for k in nonbitwise - {"actual_delta_v"}),
            "actual_delta_v_equal": reference["actual_delta_v"] == replay["actual_delta_v"],
            "impulse_absolute_tolerance": 1e-5,
            "reference_max_impulse_residual": residuals[0],
            "replay_max_impulse_residual": residuals[1],
            "max_impulse_replay_difference": delta_difference,
            "new_field_only_false_three_quarter_flag": True, "hardware_qualified": False}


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

