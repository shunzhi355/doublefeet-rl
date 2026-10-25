import numpy as np
import pytest
from tools.probe_getup_sequence import PATTERNS, sequence_targets


def test_feasibility_commands_remain_bounded_and_end_neutral():
    bounds = np.array([0.95, 1.425, 1.425, 0.95, 0.95, 1.425, 1.425, 0.95, 1.9, 1.9])
    for pattern in PATTERNS:
        for sign in (-1, 1):
            for t in np.linspace(0, 16, 101):
                assert (np.abs(sequence_targets(t, pattern, sign)) <= bounds).all()
            assert sequence_targets(16, pattern, sign) == [0.0] * 10
    with pytest.raises(ValueError):
        sequence_targets(-1, PATTERNS[0], 1)
