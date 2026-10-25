from tools.evaluate_recovery import valid_recovery_window


def test_short_contact_observer_is_explicit_and_cannot_replace_long_recovery_evaluation():
    assert valid_recovery_window(20, 28, False, False)
    assert valid_recovery_window(20, 28, True, False)
    assert not valid_recovery_window(2.5, 28, True, False)
    assert valid_recovery_window(2.5, 28, True, True)
    assert not valid_recovery_window(2.5, 28, False, True)
    assert not valid_recovery_window(2.5, 64, True, True)
    assert not valid_recovery_window(20, 28, True, True)
