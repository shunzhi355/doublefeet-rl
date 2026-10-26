import numpy as np
from tools.analyze_motion54 import correlation, error_summary, spectrum


def test_sine_frequency_rms_and_correlation():
    t = np.arange(1500) * 0.02
    x = 0.1 * np.sin(2 * np.pi * t)
    mask = np.ones(len(t), dtype=bool)
    summary = error_summary(x, mask)
    assert abs(summary["rmse"] - 0.1 / np.sqrt(2)) < 1e-12
    assert abs(summary["mean"]) < 1e-12
    assert abs(correlation(x, -x, mask) + 1) < 1e-12
    power = spectrum(x, mask, 0.02)
    assert power["peak_hz"] == 1.0
    assert power["one_hz_band_fraction"] > 0.999
    assert power["two_hz_band_fraction"] < 1e-6


def test_masks_preserve_missing_groups_and_constant_signal():
    x = np.ones(100)
    empty = np.zeros(100, dtype=bool)
    assert error_summary(x, empty)["rmse"] is None
    assert correlation(x, x, ~empty) is None
    assert spectrum(x, ~empty, 0.02)["available"] is False
    gapped = ~empty
    gapped[10] = False
    assert spectrum(np.arange(100), gapped, 0.02)["available"] is False
