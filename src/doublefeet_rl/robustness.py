"""Device-only latency buffers, shared by robustness training and unit tests."""

import torch


def upper_gyro_lag_cohort(nominal, enabled=False, half=False, three_quarter=False):
    """Complementary upper-band IDs: gyro-only focus, preserving the old joint focus."""
    if any(type(v) is not bool for v in (enabled, half, three_quarter)):
        raise ValueError("Upper gyro focus must be an explicit boolean")
    if half and three_quarter:
        raise ValueError("Fractional gyro focus modes are mutually exclusive")
    if half and not enabled:
        raise ValueError("Half upper gyro focus requires enabled gyro focus")
    if three_quarter and not enabled:
        raise ValueError("Three-quarter upper gyro focus requires enabled gyro focus")
    if not enabled:
        return None
    if nominal.ndim != 1 or nominal.dtype != torch.bool:
        raise ValueError("Expected the full boolean nominal cohort")
    mixed = (~nominal).nonzero().flatten()
    upper = mixed[len(mixed) // 2:]
    if len(upper) < 2:
        raise ValueError("Upper gyro focus requires at least two upper environments")
    if half and (len(upper) < 4 or len(upper) % 4):
        raise ValueError("Half upper gyro focus requires an upper cohort divisible by four")
    if three_quarter and (len(upper) < 8 or len(upper) % 8):
        raise ValueError("Three-quarter gyro focus requires an upper cohort divisible by eight")
    focus = torch.zeros_like(nominal)
    indices = upper[1::4 if half else 2]
    if three_quarter:
        indices = indices[torch.arange(len(indices), device=indices.device) % 4 != 3]
    focus[indices] = True
    return focus


def endpoint_lag_cohort(nominal, enabled=False):
    """Separate opt-in third of endpoint IDs; no RNG and no upper-band changes."""
    if type(enabled) is not bool:
        raise ValueError("Endpoint lag rehearsal must be an explicit boolean")
    if not enabled:
        return None
    if nominal.ndim != 1 or nominal.dtype != torch.bool:
        raise ValueError("Expected the full boolean nominal cohort")
    mixed = (~nominal).nonzero().flatten()
    lower = mixed[:len(mixed) // 2]
    endpoints = lower[::2][:len(lower) // 2]
    if len(endpoints) < 3:
        raise ValueError("Endpoint lag rehearsal needs at least three endpoint environments")
    focus = torch.zeros_like(nominal)
    focus[endpoints[::3][:len(endpoints) // 3]] = True
    return focus


def imu_action_lag_cohort(nominal, enabled=False, upper_only=False):
    """Interleave half of mixed IDs, optionally restricted to their upper band.

    The upper band uses the same global-ID split as stratify_friction; it is not
    selected by a sample value, so no random stream or actor information changes.
    """
    if type(enabled) is not bool or type(upper_only) is not bool:
        raise ValueError("Joint-lag focus must be an explicit boolean")
    if upper_only and not enabled:
        raise ValueError("Upper-only selection requires enabled joint-lag focus")
    if not enabled:
        return None
    if nominal.ndim != 1 or nominal.dtype != torch.bool:
        raise ValueError("Expected the full boolean nominal cohort")
    mixed = (~nominal).nonzero().flatten()
    if upper_only:
        mixed = mixed[len(mixed) // 2:]
    if len(mixed) < 2:
        raise ValueError("Joint-lag focus requires at least two mixed environments")
    focus = torch.zeros_like(nominal)
    focus[mixed[::2][:len(mixed) // 2]] = True
    return focus


def focused_delay_samples(samples, env_ids, focus, bounds, source):
    """After existing draws, change only action/IMU samples in the global focus cohort.

    Never mutate the input or draw random numbers. Joint feedback keeps its exact
    original independent samples; nominal zeroing remains the caller's operation.
    """
    if focus is None:
        return samples
    if (tuple(bounds) != (0, 1) or any(type(v) is not int for v in bounds)
            or source not in ("action", "gyro", "gravity", "q", "qd")):
        raise ValueError("Joint-lag focus supports only known channels with integer0/1 bounds")
    if (focus.ndim != 1 or focus.dtype != torch.bool
            or env_ids.ndim != 1 or env_ids.dtype != torch.long
            or samples.ndim != 1 or samples.dtype != torch.long
            or samples.shape != env_ids.shape
            or samples.device != focus.device or samples.device != env_ids.device
            or bool(((env_ids < 0) | (env_ids >= len(focus))).any())
            or bool(((samples < 0) | (samples > 1)).any())):
        raise ValueError("Expected0/1 samples, global IDs and full boolean focus mask")
    if source in ("q", "qd"):
        return samples
    return torch.where(focus[env_ids], torch.ones_like(samples), samples)


def stratify_friction(samples, env_ids, nominal, bounds, split=None):
    """Map one existing uniform draw to two equally sized mixed-env bands.

    Opt-in, no random draws. Cohorts use global nonnominal IDs, so partial calls
    cannot reshuffle assignments. None returns the original tensor unchanged.
    The caller retains its existing exact nominal-mu override.
    """
    if split is None:
        return samples, None
    import math

    if (len(bounds) != 2
            or any(isinstance(v, bool) or not isinstance(v, (float, int))
                   or not math.isfinite(v) for v in (*bounds, split))
            or not 0 < bounds[0] < split < bounds[1] <= 2):
        raise ValueError("Friction split must be finite and strictly inside positive bounds<=2")
    if (nominal.ndim != 1 or nominal.dtype != torch.bool
            or env_ids.ndim != 1 or env_ids.dtype != torch.long
            or samples.ndim != 1 or samples.shape != env_ids.shape
            or not samples.is_floating_point()
            or samples.device != nominal.device or samples.device != env_ids.device
            or bool(((env_ids < 0) | (env_ids >= len(nominal))).any())
            or not bool(torch.isfinite(samples).all())
            or bool(((samples < bounds[0]) | (samples > bounds[1])).any())):
        raise ValueError("Expected finite in-range samples, global IDs and a full boolean cohort")
    mixed_ids = (~nominal).nonzero().flatten()
    if len(mixed_ids) < 2:
        raise ValueError("At least two mixed environments are required for stratification")
    lower = torch.zeros_like(nominal)
    lower[mixed_ids[:len(mixed_ids) // 2]] = True
    low, high = bounds
    quantile = (samples - low) / (high - low)
    mapped = torch.where(lower[env_ids], low + quantile * (split - low),
                         split + quantile * (high - split))
    return torch.where(nominal[env_ids], samples, mapped), lower


def friction_endpoint_samples(samples, env_ids, nominal, lower, bounds, enabled=False):
    """Replace half the existing lower-band draws by the low endpoint, without RNG.

    Default is an exact identity. Global interleaved lower-band IDs make partial
    calls stable. Nominal overrides remain the caller's responsibility.
    """
    if type(enabled) is not bool:
        raise ValueError("Endpoint focus must be an explicit boolean")
    if not enabled:
        return samples, None
    import math

    if (len(bounds) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(v) for v in bounds)
            or not 0 < bounds[0] < bounds[1] <= 2):
        raise ValueError("Endpoint focus needs finite positive ordered friction bounds")
    if (lower is None or nominal.ndim != 1 or nominal.dtype != torch.bool
            or lower.shape != nominal.shape or lower.dtype != torch.bool
            or env_ids.ndim != 1 or env_ids.dtype != torch.long
            or samples.ndim != 1 or samples.shape != env_ids.shape
            or not samples.is_floating_point()
            or any(t.device != samples.device for t in (nominal, lower, env_ids))
            or bool((lower & nominal).any())
            or bool(((env_ids < 0) | (env_ids >= len(nominal))).any())
            or not bool(torch.isfinite(samples).all())
            or bool(((samples < bounds[0]) | (samples > bounds[1])).any())):
        raise ValueError("Endpoint focus needs valid samples, global IDs and disjoint bands")
    mixed = (~nominal).nonzero().flatten()
    expected_lower = torch.zeros_like(nominal)
    expected_lower[mixed[:len(mixed) // 2]] = True
    low_ids = lower.nonzero().flatten()
    if not torch.equal(lower, expected_lower) or len(low_ids) < 2:
        raise ValueError("Endpoint focus requires the original balanced lower cohort")
    endpoint = torch.zeros_like(nominal)
    endpoint[low_ids[::2][:len(low_ids) // 2]] = True
    return torch.where(endpoint[env_ids], torch.full_like(samples, bounds[0]), samples), endpoint


def nominal_cohort(count, fraction, device):
    """Training-only exact nominal environments; evaluation must use fraction zero."""
    import math

    if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 <= fraction <= 0.5:
        raise ValueError("Nominal training fraction must be finite in [0,.5]")
    return torch.arange(count, device=device) < round(count * fraction)


def material_shape_groups(labels, num_envs):
    """Resolve by actual Newton shape labels, never assume contiguous robot shapes.

    Static arena shapes can be interleaved between robot visual/collision shapes.
    Only this project's Robot and floor paths are in scope.
    """
    import re

    robots = [[] for _ in range(num_envs)]
    floors = []
    for i, label in enumerate(labels):
        match = re.match(r"^/World/envs/env_(\d+)/Robot/", label)
        if match:
            env_id = int(match[1])
            if not 0 <= env_id < num_envs:
                raise ValueError("Unexpected robot environment in native model")
            robots[env_id].append(i)
        elif re.fullmatch(r"/World/envs/env_\d+/Track/BoardCollider", label) or label.startswith(
            "/World/ground/"
        ):
            floors.append(i)
    if not floors or not all(robots) or len({len(ids) for ids in robots}) != 1:
        raise ValueError("Missing floor/robot shapes or inconsistent environment replication")
    return robots, floors


class StepDelay:
    """Per-environment integer-step delay; reset repeats first data, never zero pads.

    Multiple observation reads during the same control step do not advance time.
    Delays are selected once per episode, not jittered independently per sample.
    """

    def __init__(self, count, width, bounds, device):
        low, high = bounds
        if type(low) is not int or type(high) is not int or not 0 <= low <= high <= 2:
            raise ValueError("Latency must be 0..2 integer policy steps")
        self.bounds = (low, high)
        self.history = torch.zeros(count, high + 1, width, device=device)
        self.delay = torch.zeros(count, dtype=torch.long, device=device)
        self.last_step = torch.full((count,), -1, dtype=torch.long, device=device)
        self.ready = torch.zeros(count, dtype=torch.bool, device=device)
        self.indices = torch.arange(count, device=device)
        self.reset()

    def reset(self, env_ids=None):
        ids = self.indices if env_ids is None else self.indices[env_ids]
        self.ready[ids] = False
        self.last_step[ids] = -1
        self.delay[ids] = torch.randint(
            self.bounds[0], self.bounds[1] + 1, (len(ids),), device=self.history.device
        )

    def update(self, value, step):
        first = ~self.ready
        advance = self.ready & (self.last_step != step)
        shifted = torch.cat((value[:, None], self.history[:, :-1]), dim=1)
        self.history.copy_(torch.where(advance[:, None, None], shifted, self.history))
        self.history.copy_(torch.where(first[:, None, None], value[:, None], self.history))
        self.ready[:] = True
        self.last_step[:] = step
        return self.history[self.indices, self.delay].clone()


def impulse_metrics(count, delta, tilt, speed_error, yaw_error, active, dt):
    """Per-impulse transient audit, including censored/failed first episodes.

    Stable = tilt <10 deg, |speed error| <.03 m/s, |yaw error| <.12 rad/s
    continuously for .5 s, within 3 s after impulse. Not a fall-recovery test.
    """
    import math

    result = []
    window, hold = round(3 / dt), round(0.5 / dt)

    def summary(begin, end, env):
        valid = active[begin:end, env]
        if not bool(valid.any()):
            return None
        return {
            "samples": int(valid.sum()),
            "tilt_p95_deg": float(tilt[begin:end, env][valid].quantile(0.95)) * 180 / math.pi,
            "tilt_max_deg": float(tilt[begin:end, env][valid].max()) * 180 / math.pi,
            "speed_error_rmse_m_s": float(
                speed_error[begin:end, env][valid].square().mean().sqrt()
            ),
            "yaw_error_rmse_rad_s": float(yaw_error[begin:end, env][valid].square().mean().sqrt()),
        }

    for env in range(count.shape[1]):
        previous = torch.cat((torch.zeros_like(count[:1, env]), count[:-1, env]))
        starts = ((count[:, env] > previous) & active[:, env]).nonzero().flatten().tolist()
        records = []
        for start in starts:
            end = min(start + window + 1, count.shape[0])
            valid = active[start:end, env]
            stable = (
                valid
                & (tilt[start:end, env] < math.radians(10))
                & (speed_error[start:end, env].abs() < 0.03)
                & (yaw_error[start:end, env].abs() < 0.12)
            )
            settling = None
            for i in range(max(0, len(stable) - hold + 1)):
                if stable[i : i + hold].all():
                    settling = (i + hold) * dt
                    break
            before = max(0, start - window)
            records.append(
                {
                    "time_s": (start + 1) * dt,
                    "delta_v": delta[start, env].tolist(),
                    "nonzero_impulse": bool(delta[start, env].abs().max() > 1e-9),
                    "peak_tilt_deg": float(tilt[start:end, env][valid].max()) * 180 / math.pi,
                    "settling_completion_s": settling,
                    "full_window_observed": end - start >= window and bool(valid.all()),
                    "failed_or_censored": not bool(valid.all()) or end - start < window,
                    "pre3s_summary": summary(before, start, env),
                    "pre3s_complete_without_other_impulse": (
                        start - before >= window
                        and bool(active[before:start, env].all())
                        and bool((count[before:start, env] == previous[start]).all())
                    ),
                    "post_first1s_summary": summary(start, min(end, start + round(1 / dt)), env),
                    "post_last1s_summary": summary(min(end, start + round(2 / dt)), end, env),
                    "summary_scope": "Additional descriptive diagnostics only; no changed gates. "
                    "Pre/post windows include normal gait motion and are not a "
                    "paired no-push counterfactual. Legacy absolute settling is retained.",
                }
            )
        result.append({"env": env, "impulses": records})
    return result
