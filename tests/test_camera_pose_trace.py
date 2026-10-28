import sys
from types import SimpleNamespace

import pytest
import torch
from tools.camera_pose_trace import snapshot_camera_cache


class CameraCache:
    @property
    def data(self):
        raise AssertionError("A passive snapshot must never trigger a lazy sensor update")


def cache():
    camera = CameraCache()
    camera._data = SimpleNamespace(
        pos_w=SimpleNamespace(torch=torch.tensor([[1., 2., .3], [6., 7., .4]])),
        quat_w_world=SimpleNamespace(torch=torch.tensor([[0., 0., 0., 1.]]*2)),
    )
    camera._render_data = SimpleNamespace(camera_transforms=torch.tensor([
        [[1., 2., .3, .5, -.5, -.5, .5], [6., 7., .4, .5, -.5, -.5, .5]]
    ]))
    camera._frame = SimpleNamespace(torch=torch.tensor([3, 4]))
    camera._timestamp = torch.tensor([.08, .12])
    camera._timestamp_last_update = torch.tensor([.08, .08])
    camera._is_outdated = torch.tensor([False, True])
    return camera


def test_snapshot_never_requests_data_or_updates_and_owns_all_memory():
    camera = cache()
    origins = torch.tensor([[0., 0., 0.], [5., 5., 0.]])
    original = camera._data.pos_w.torch.clone()
    rng = torch.get_rng_state().clone()
    values = snapshot_camera_cache(camera, origins, to_torch=lambda x: x)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(camera._data.pos_w.torch, original)
    torch.testing.assert_close(values["cached_camera_position"],
                               torch.tensor([[1., 2., .3], [1., 2., .4]]))
    assert values["sensor_outdated"].tolist() == [False, True]
    for value in values.values():
        value.zero_()
    assert torch.equal(camera._data.pos_w.torch, original)
    assert camera._frame.torch.tolist() == [3, 4]
    assert camera._render_data.camera_transforms[0, 1, 0] == 6
    assert camera._timestamp[0] > 0 and camera._is_outdated[1]
    assert origins[1, 0] == 5


def test_unknown_runtime_transform_layout_is_rejected():
    camera = cache()
    camera._render_data.camera_transforms = torch.zeros(2, 1, 7)
    with pytest.raises(ValueError, match="transform layout"):
        snapshot_camera_cache(camera, torch.zeros(2, 3), to_torch=lambda x: x)


def test_nonfinite_cached_pose_is_rejected_without_repairing_sensor_data():
    camera = cache()
    camera._data.pos_w.torch[0, 0] = float("nan")
    with pytest.raises(ValueError, match="cached_camera_position"):
        snapshot_camera_cache(camera, torch.zeros(2, 3), to_torch=lambda x: x)
    assert torch.isnan(camera._data.pos_w.torch[0, 0])


@pytest.mark.parametrize("extra", [[], ["--camera-trace-dir", "unused"]])
def test_camera_pose_trace_requires_destinations_before_simulator_import(
    tmp_path, monkeypatch, extra,
):
    from tools.evaluate_policy import main

    monkeypatch.setattr(sys, "argv", ["evaluate", "--output", str(tmp_path/"unused.json"),
                                     "--camera-capture-pose-trace", *extra])
    with pytest.raises(SystemExit):
        main()
    assert not (tmp_path/"unused.json").exists()
