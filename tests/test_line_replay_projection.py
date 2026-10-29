import copy

import numpy as np
from tools.diagnose_line84 import compare_historical


def test_named_path_projection_does_not_hide_numeric_report_or_trajectory_changes(tmp_path):
    before = dict(checkpoint='/old/model.pt',camera_trace_directory=None,mean_speed_m_s=.06,
        overrides=['env.scene.robot.spawn.usd_path=/old/model.usd','env.nominal_fraction=0.0'])
    after = copy.deepcopy(before)
    after.update(checkpoint='/new/copy.pt',camera_trace_directory='/new/images',
                 overrides=['env.scene.robot.spawn.usd_path=/new/copy.usd',
                            'env.nominal_fraction=0.0'],visual_controller_parameters={'roi':1})
    a,b = tmp_path/'old.npz',tmp_path/'new.npz'
    np.savez(a,speed=np.array([[.06]],dtype=np.float32))
    np.savez(b,speed=np.array([[.06]],dtype=np.float32),control_command=np.zeros((1,1,3)))
    exact = compare_historical(before,after,a,b)
    assert exact['historical_report_equal_after_named_provenance_projection']
    assert exact['all_common_raw_buffers_exact']
    after['mean_speed_m_s'] = .055
    np.savez(b,speed=np.array([[.055]],dtype=np.float32))
    changed = compare_historical(before,after,a,b)
    assert not changed['historical_report_equal_after_named_provenance_projection']
    assert changed['differing_report_fields']==['mean_speed_m_s']
    assert not changed['all_common_raw_buffers_exact']
    assert changed['buffers']['speed']['maximum_absolute_difference']>0


def test_shorter_failed_replay_is_recorded_instead_of_assumed_equal(tmp_path):
    report = dict(checkpoint='model.pt',camera_trace_directory=None,
                  overrides=['env.scene.robot.spawn.usd_path=model.usd'])
    a,b = tmp_path/'old.npz',tmp_path/'new.npz'
    np.savez(a,speed=np.zeros((5,2),dtype=np.float32))
    np.savez(b,speed=np.zeros((3,2),dtype=np.float32))
    result = compare_historical(report,report,a,b)
    assert not result['all_common_raw_buffers_exact']
    assert not result['buffers']['speed']['shape_equal']
    assert result['buffers']['speed']['maximum_absolute_difference'] is None
