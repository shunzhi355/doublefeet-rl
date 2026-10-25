"""Pure acceptance checks; no simulator, rewards, or training-state dependency."""

import math


def contact_speed_metrics(speed, speed_error, contact):
    """Diagnostic only: speed conditional on measured support, not a new gate."""
    if speed.ndim != 1 or speed_error.shape != speed.shape or contact.shape != (len(speed), 2):
        raise ValueError("Expected sample vectors and sample-by-two-foot contacts")
    masks = {
        "both": contact[:, 0] & contact[:, 1],
        "right_only": contact[:, 0] & ~contact[:, 1],
        "left_only": ~contact[:, 0] & contact[:, 1],
        "neither": ~contact[:, 0] & ~contact[:, 1],
    }
    result = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        result[name] = {
            "samples": count,
            "fraction": count / len(speed) if len(speed) else 0.0,
            "mean_speed_m_s": float(speed[mask].mean()) if count else None,
            "speed_std_m_s": float(speed[mask].std(unbiased=False)) if count else None,
            "speed_rmse_m_s": float(speed_error[mask].square().mean().sqrt()) if count else None,
        }
    return result


def foot_phase_metrics(contact, desired, height, minimum_clearance=None):
    """Conditional metrics keep the long stance phase from hiding missed swings.

    Inputs are sample-by-foot tensors. Transition bands are excluded, not counted
    as successful stance or swing. Heights are sole reference points, not corners.
    """
    result = []
    for foot in range(2):
        swing = desired[:, foot] < 0.2
        stance = desired[:, foot] > 0.8
        result.append(
            {
                "swing_samples": int(swing.sum()),
                "stance_samples": int(stance.sum()),
                "swing_unloaded_fraction": (
                    float((~contact[swing, foot]).float().mean()) if swing.any() else None
                ),
                "stance_loaded_fraction": (
                    float(contact[stance, foot].float().mean()) if stance.any() else None
                ),
                "swing_reference_height_mean_m": (
                    float(height[swing, foot].mean()) if swing.any() else None
                ),
                "swing_reference_height_p95_m": (
                    float(height[swing, foot].quantile(0.95)) if swing.any() else None
                ),
                "swing_minimum_clearance_mean_m": (
                    float(minimum_clearance[swing, foot].mean())
                    if swing.any() and minimum_clearance is not None
                    else None
                ),
                "swing_clear_fraction": (
                    float((minimum_clearance[swing, foot] > 0.002).float().mean())
                    if swing.any() and minimum_clearance is not None
                    else None
                ),
            }
        )
    return result


def stage_failures(metrics, *, survived, seconds):
    """Return reasons a single starting pose has not passed the locomotion stage."""
    failures = []
    if not survived:
        failures.append("first_episode_failed")
    if seconds < 30:
        failures.append("less_than_30_seconds")
    scalar_names = (
        "mean_speed_m_s",
        "mean_command_speed_m_s",
        "speed_rmse_m_s",
        "raw_clip_fraction",
        "contact_reference_slip_m_s",
        "contact_phase_agreement",
        "yaw_rate_rmse_rad_s",
        "mean_yaw_rate_rad_s",
        "mean_command_yaw_rate_rad_s",
    )
    if any(not math.isfinite(metrics.get(name, math.nan)) for name in scalar_names):
        return [*failures, "missing_or_nonfinite_metrics"]
    command = metrics["mean_command_speed_m_s"]
    if abs(metrics["mean_speed_m_s"] - command) > max(0.005, 0.2 * abs(command)):
        failures.append("mean_speed_tracking")
    yaw_command = metrics["mean_command_yaw_rate_rad_s"]
    if abs(metrics["mean_yaw_rate_rad_s"] - yaw_command) > max(0.02, 0.2 * abs(yaw_command)):
        failures.append("mean_yaw_tracking")
    for name, limit in (
        ("speed_rmse_m_s", 0.035),
        ("raw_clip_fraction", 0.05),
        ("contact_reference_slip_m_s", 0.02),
        ("yaw_rate_rmse_rad_s", 0.06),
    ):
        if metrics[name] >= limit:
            failures.append(name)
    if metrics["contact_phase_agreement"] <= 0.75:
        failures.append("contact_phase_agreement")
    if not metrics.get("target_rate_pass", False):
        failures.append("target_rate_limit")
    joints = metrics.get("joint_clip_fractions", [])
    if len(joints) != 10 or any(not math.isfinite(x) or x >= 0.10 for x in joints):
        failures.append("individual_joint_saturation")
    feet = metrics.get("foot_contact_slip_m_s", [])
    if len(feet) != 2 or any(not math.isfinite(x) or x >= 0.02 for x in feet):
        failures.append("individual_foot_slip")
    phase = metrics.get("feet_phase", [])
    for name, minimum in (
        ("swing_unloaded_fraction", 0.5),
        ("stance_loaded_fraction", 0.85),
        ("swing_clear_fraction", 0.5),
    ):
        if len(phase) != 2 or any(
            foot.get(name) is None or not math.isfinite(foot[name]) or foot[name] < minimum
            for foot in phase
        ):
            failures.append(name)
    return failures


def line_failures(metrics, *, survived, seconds, progress_m, lap_length):
    """A numerical gate for ONE seed/start, not final visual/robustness acceptance."""
    failures = stage_failures(metrics, survived=survived, seconds=seconds)
    if seconds < 150:
        failures.append("less_than_150_seconds")
    if not math.isfinite(progress_m) or progress_m < lap_length:
        failures.append("no_complete_lap")
    for name, limit in (("cross_track_mean_m", 0.03), ("cross_track_p95_m", 0.07)):
        if not math.isfinite(metrics.get(name, math.nan)) or metrics[name] >= limit:
            failures.append(name)
    if abs(metrics.get("mean_speed_m_s", math.inf) - 0.06) > 0.01:
        failures.append("line_speed_target")
    return failures
