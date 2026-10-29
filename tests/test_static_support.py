from pathlib import Path

import numpy as np
import pytest
from tools.static_support import UrdfTree, axis_rotation, support_certificate


def test_gravity_virtual_work_matches_finite_difference_energy_for_all_ten_joints():
    tree = UrdfTree(Path(__file__).parents[1]/'src/doublefeet_rl/assets/data/doublefeet/robot.urdf')
    q = np.linspace(-.2,.2,10)
    root = np.eye(4)
    root[:3,:3] = axis_rotation([0,1,0],.3)
    gravity,_,mass = tree.gravity(tree.forward(q,root))
    np.testing.assert_allclose(gravity[:3],[0,0,-mass*9.81],atol=1e-12)
    epsilon = 1e-6
    for i in range(10):
        direction = np.eye(10)[i]*epsilon
        plus = tree.gravity(tree.forward(q+direction,root))[1]
        minus = tree.gravity(tree.forward(q-direction,root))[1]
        assert abs((plus-minus)/(2*epsilon)+gravity[6+i])<1e-8


def test_unactuated_root_moment_balance_rejects_com_outside_support(tmp_path):
    pytest.importorskip('scipy')
    path = tmp_path/'block.urdf'
    text = ('<robot name="block"><link name="base_link"><inertial>'
            '<origin xyz="{x} 0 0"/><mass value="2"/></inertial></link></robot>')
    contacts = [('base_link',[x,y,-.1]) for x in (-.05,.05) for y in (-.05,.05)]
    root = np.eye(4)
    root[2,3] = .1
    for x,expected in ((0,True),(.2,False)):
        path.write_text(text.format(x=x))
        tree = UrdfTree(path)
        result = support_certificate(tree,tree.forward([],root),contacts,None,
                                     [],[],[],[],.3)
        assert result['feasible']==expected
        if expected:
            np.testing.assert_allclose(np.sum(result['contact_forces_N'],axis=0),
                                       [0,0,19.62],atol=1e-8)
