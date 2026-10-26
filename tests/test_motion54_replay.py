from copy import deepcopy

import pytest
from tools.diagnose_motion54 import JOBS, assert_equal_report, canonical_report


def report():
    return dict(checkpoint="old.pt", overrides=["env.scene.robot.spawn.usd_path=old.usd", "x=1"],
                yaw_rate_rmse_rad_s=0.061369, accepted=False, per_environment=[{"index": 0}],
                first_episode_failures=[[]], initial_domain={"mu": [0.65]})


def test_only_paths_and_new_trace_receipt_normalized():
    a = report()
    before = deepcopy(a)
    b = deepcopy(a)
    b["checkpoint"] = "new.pt"
    b["overrides"][0] = "env.scene.robot.spawn.usd_path=new.usd"
    b["motion_trace"] = {"sha256": "diagnostic"}
    assert_equal_report(a, b)
    assert a == before
    assert canonical_report(a) == canonical_report(b)


@pytest.mark.parametrize("key,value", [
    ("yaw_rate_rmse_rad_s", 0.061368), ("accepted", True),
    ("per_environment", [{"index": 1}]), ("initial_domain", {"mu": [0.66]}),
    ("first_episode_failures", [["fallen"]]), ("new_unreviewed_field", 1),
    ("new_unreviewed_field", None),
])
def test_historical_field_changes_never_waived(key, value):
    a, b = report(), report()
    b[key] = value
    with pytest.raises(ValueError, match="Historical report mismatch"):
        assert_equal_report(a, b)


def test_complete_predeclared_jobs_keep_plain_controls_and_all_three_cases():
    assert len(JOBS) == 8
    assert JOBS[:4] == (("54", "feedback_q1_qd1", False), ("54", "feedback_q1_qd1", True),
                        ("54", "mixed_line_1", False), ("54", "mixed_line_1", True))
    assert sum(trace for _, _, trace in JOBS) == 6
    for version in ("51", "54"):
        assert {name for v, name, trace in JOBS if v == version and trace} == {
            "feedback_q1_qd1", "mixed_line_1", "mixed_line_7"}
