import copy

import pytest
from tools.prepare_recovery_states import select_states
from tools.prepare_robustness import PAYLOAD_SHA

from doublefeet_rl.parameters import JOINT_NAMES


def report():
    states = []
    for sign in (1, 1, -1, -1):
        states.append({"joint_position": [0.]*10, "joint_velocity": [0.]*10,
                       "base_velocity": [0.]*6, "position": [0., 0., .05],
                       "quat_xyzw": [0., sign*2**-.5, 0., 2**-.5],
                       "gravity_body": [sign, 0., 0.], "stationary": True})
    return {"task": "DoubleFeet-Recovery-v0", "physics_finite": True,
            "payload_sha256": PAYLOAD_SHA, "joint_order": list(JOINT_NAMES),
            "template_ids": [18, 37, 56, 75], "settled_states": states}


def test_settled_selection_does_not_repair_bad_native_states():
    source = report()
    before = copy.deepcopy(source)
    selected = select_states(source)
    assert len(selected) == 4 and source == before
    assert [r["family"] for r in selected] == ["prone", "prone", "supine", "supine"]
    source["settled_states"][0]["joint_velocity"][1] = 2.
    with pytest.raises(ValueError, match="at least two"):
        select_states(source)


def test_settled_selection_rejects_bad_source_and_unstable_perching():
    source = report()
    source["payload_sha256"] = "wrong"
    with pytest.raises(ValueError, match="exact payload"):
        select_states(source)
    source = report()
    source["settled_states"][0]["position"][2] = .15
    with pytest.raises(ValueError, match="at least two"):
        select_states(source)
