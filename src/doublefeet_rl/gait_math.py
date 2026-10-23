"""Two-foot timing functions usable without the simulator."""

import math

import torch


def is_moving(velocity):
    return (velocity[:, :2] != 0).any(-1) | (velocity[:, 2].abs() > 0.02)


def foot_phase(phase, duty):
    raw = (phase[:, None] + phase.new_tensor([0.0, 0.5])) % 1.0
    duty = duty[:, None]
    return torch.where(raw < duty, 0.5 * raw / duty, 0.5 + 0.5 * (raw - duty) / (1.0 - duty))


def stance_probability(phase, width=0.04):
    cdf = torch.distributions.Normal(0.0, width).cdf
    return cdf(phase) * (1 - cdf(phase - 0.5)) + cdf(phase - 1) * (1 - cdf(phase - 1.5))


def clock(phase, moving):
    return torch.sin(2 * math.pi * phase) * moving[:, None]


def clearance_target(phase, clearance):
    swing = ((phase - 0.5) * 2).clamp(0, 1)
    return clearance[:, None] * (1 - (2 * swing - 1).abs())
