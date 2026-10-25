"""Device-only latency buffers, shared by robustness training and unit tests."""

import torch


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
    window, hold = round(3 / dt), round(.5 / dt)
    for env in range(count.shape[1]):
        previous = torch.cat((torch.zeros_like(count[:1, env]), count[:-1, env]))
        starts = ((count[:, env] > previous) & active[:, env]).nonzero().flatten().tolist()
        records = []
        for start in starts:
            end = min(start + window + 1, count.shape[0])
            valid = active[start:end, env]
            stable = (valid & (tilt[start:end, env] < math.radians(10))
                      & (speed_error[start:end, env].abs() < .03)
                      & (yaw_error[start:end, env].abs() < .12))
            settling = None
            for i in range(max(0, len(stable) - hold + 1)):
                if stable[i:i + hold].all():
                    settling = (i + hold) * dt
                    break
            records.append({
                "time_s": (start + 1) * dt, "delta_v": delta[start, env].tolist(),
                "peak_tilt_deg": float(tilt[start:end, env][valid].max()) * 180 / math.pi,
                "settling_completion_s": settling,
                "full_window_observed": end - start >= window and bool(valid.all()),
                "failed_or_censored": not bool(valid.all()) or end - start < window,
            })
        result.append({"env": env, "impulses": records})
    return result
