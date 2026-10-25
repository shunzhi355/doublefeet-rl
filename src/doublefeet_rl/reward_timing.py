"""Predict the next gait clock without changing state.

Exact for the reviewed fixed1Hz, continuously moving training profiles. This
does not predict a future random frequency/standing-command resampling event.
"""

import torch

from doublefeet_rl.gait_math import foot_phase, stance_probability


def forecast_gait(phase, command, moving, step_dt, lead_steps=1):
    if lead_steps not in (0, 1) or not 0 < step_dt <= 0.1:
        raise ValueError("Only current or next bounded policy tick is supported")
    predicted = (phase + lead_steps * step_dt * command[:, 0] * moving) % 1
    feet = foot_phase(predicted, command[:, 1])
    desired = torch.where(moving[:, None], stance_probability(feet), 1.0)
    return feet, desired
