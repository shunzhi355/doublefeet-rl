import numpy as np
import pytest
from tools.support_pose import single_support_pose

from doublefeet_rl.parameters import ACTION_SCALE


@pytest.mark.parametrize("side", [0, 1])
def test_single_support_probe_pose_has_margin_and_clears_the_other_foot(side):
    pose = single_support_pose(side)
    assert min(pose["support_margin_xy_m"]) > 0.003
    assert pose["sole_minimum_height_m"][side] == pytest.approx(0.002)
    assert pose["sole_minimum_height_m"][1 - side] > 0.01
    assert (abs(np.array(pose["joint_position"])) <= ACTION_SCALE).all()
    assert np.linalg.norm(pose["root_pose_xyzw"][3:]) == pytest.approx(1)
