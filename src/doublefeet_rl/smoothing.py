"""Deployment-portable target filter. Does not alter motor physical limits."""

import math


def smooth_target(goal, previous, dt, max_rate=2.0, time_constant=0.05):
    if dt <= 0 or max_rate <= 0 or time_constant <= 0:
        raise ValueError("Filter time/rate parameters must be positive")
    alpha = -math.expm1(-dt / time_constant)
    delta = ((goal - previous) * alpha).clamp(-max_rate * dt, max_rate * dt)
    return previous + delta


def normalized_squared_error(error, tolerance, cap=4.0):
    if tolerance <= 0 or cap <= 0:
        raise ValueError("Tolerance and cap must be positive")
    return (error / tolerance).square().clamp_max(cap)
