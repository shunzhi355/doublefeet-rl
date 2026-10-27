import numpy as np
import pytest
from tools.analyze_auxiliary61_motion import ac_bands, summarize, transition_window


@pytest.mark.parametrize("frequency", [0.3, 1.0, 3.0, 6.0, 15.0])
def test_ac_bands_account_all_power(frequency):
    t = np.arange(1500) * .02
    x = 2 + np.sin(2 * np.pi * frequency * t)
    s = ac_bands(x, np.ones(1500, dtype=bool), .02)
    assert s["available"] and abs(s["peak_hz"] - frequency) < .04
    assert abs(sum(s["fractions"].values()) - 1) < 1e-10
    assert max(s["fractions"].values()) > .99


def test_spectrum_does_not_invent_dc_power_or_fill_gaps():
    mask = np.ones(100, dtype=bool)
    assert not ac_bands(np.ones(100), mask, .02)["available"]
    mask[40] = False
    assert not ac_bands(np.arange(100), mask, .02)["available"]


def test_command_transition_disjoint_complete_partition():
    c = np.r_[np.zeros(20), np.ones(100) * .1]
    c[60] += 1e-8
    events, mask = transition_window(c, 50)
    assert events.tolist() == [20] and mask.sum() == 50
    assert mask[20:70].all() and not mask[:20].any() and not mask[70:].any()
    with pytest.raises(ValueError):
        transition_window(c, 0)


def test_summary_keeps_bias_and_group_energy_without_mutation():
    n = 200
    t = np.arange(n) * .02
    e = .01 + .05 * np.sin(2 * np.pi * t)
    data = dict(yaw_error=e[:, None], yaw_rate=e[:, None],
                quality_mask=np.ones((n, 1), dtype=bool),
                first_active=np.ones((n, 1), dtype=bool),
                contact=np.ones((n, 1, 2)), desired_contact=np.ones((n, 1, 2)),
                push_count=np.zeros((n, 1)), push_delta=np.zeros((n, 1, 6)),
                roll=np.zeros((n, 1)), qdot=np.zeros((n, 1, 10)))
    protected = {k: v.copy() for k, v in data.items()}
    s = summarize(data, 0, .02)
    assert abs(s["mean_bias_squared_fraction"] - .0001 / (.0001 + .0025 / 2)) < 1e-10
    for category in s["observed_group_energy"].values():
        assert abs(sum(g["time_fraction"] for g in category.values()) - 1) < 1e-10
        assert abs(sum(g["squared_error_fraction"] for g in category.values()) - 1) < 1e-10
    assert all(np.array_equal(protected[k], v) for k, v in data.items())
