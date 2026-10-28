"""Copy existing command buffers only; never read a sensor or update a controller."""

import torch

CONTROLLER_WIDTHS = {
    "control_command": 3, "control_confidence": 0,
    "control_age": 0, "control_ground_target": 2, "control_ground_valid": 0,
    "control_error": 0, "control_error_valid": 0, "control_integral_state": 2,
    "control_heading_rate": 0, "control_body_target": 0, "control_pitch_rate": 0,
    "control_gravity": 3, "control_conversion_valid": 0, "control_body_correction": 0,
}


def controller_snapshot(line):
    zero = torch.zeros_like(line.age)
    integral = line.visual_integrator
    heading = line.heading_filter
    values = dict(
        control_command=line.command, control_confidence=line.confidence,
        control_age=line.age, control_ground_target=line.ground_target_xy,
        control_ground_valid=line.ground_target_valid,
        control_error=line.visual_error, control_error_valid=line.visual_error_valid,
        control_integral_state=(torch.stack((integral.filtered_error, integral.bias), -1)
                                if integral is not None else zero[:, None].expand(-1, 2)),
        control_heading_rate=line.heading_yaw_rate, control_body_target=line.body_yaw_target,
        control_pitch_rate=line.heading_pitch_rate, control_gravity=line.heading_gravity,
        control_conversion_valid=line.heading_conversion_valid,
        control_body_correction=heading.correction if heading is not None else zero,
    )
    assert set(values) == set(CONTROLLER_WIDTHS)
    for name, width in CONTROLLER_WIDTHS.items():
        shape = line.age.shape+((width,) if width else ())
        if values[name].shape != shape:
            raise ValueError("Invalid visual controller buffer: "+name)
    return values


def controller_parameters(cfg):
    return {name: getattr(cfg, name) for name in (
        "steering_mode", "target_speed", "ramp_time_s", "yaw_limit", "pursuit_yaw_gain",
        "pursuit_target_roi",
        "linear_accel", "yaw_accel", "visual_integral", "visual_integral_gain",
        "visual_integral_limit", "visual_error_filter_s", "pursuit_body_yaw_compensation",
        "pursuit_body_filter_s", "pursuit_body_filter_limit",
    )}
