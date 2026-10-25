import numpy as np
import pytest
from tools.probe_getup_sequence import CROUCH_PATTERNS, PATTERNS, sequence_targets


def test_feasibility_commands_remain_bounded_and_end_neutral():
    bounds = np.array([0.95, 1.425, 1.425, 0.95, 0.95, 1.425, 1.425, 0.95, 1.9, 1.9])
    for profile, patterns in (("hip_only", PATTERNS), ("crouch", CROUCH_PATTERNS)):
        for pattern in patterns:
            for sign in (-1, 1):
                for t in np.linspace(0, 16, 101):
                    assert (np.abs(sequence_targets(t, pattern, sign, profile)) <= bounds).all()
                assert sequence_targets(16, pattern, sign, profile) == [0.0] * 10
    with pytest.raises(ValueError):
        sequence_targets(-1, PATTERNS[0], 1)
