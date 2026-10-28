"""Copy already-rendered Newton camera caches without requesting a sensor update.

Private runtime fields are intentionally explicit for a bounded diagnostic. These
sensor clock values are SDK bookkeeping, not measured RGB exposure timestamps.
"""

import torch


def snapshot_camera_cache(camera, origins, *, to_torch=None):
    if to_torch is None:
        import warp as wp

        to_torch = wp.to_torch
    count = origins.shape[0]
    if tuple(origins.shape) != (count, 3):
        raise ValueError("Expected one world origin per camera")
    # Do not access camera.data, frame views, FK, renderer calls or sample APIs.
    # The command already fetched RGB and the evaluator already saved its PNG.
    data = camera._data
    transform = to_torch(camera._render_data.camera_transforms)
    if tuple(transform.shape) != (1, count, 7):
        raise ValueError("Unexpected Newton camera transform layout")
    result = {
        "cached_camera_position": data.pos_w.torch.clone(),
        "cached_camera_quaternion_xyzw_world": data.quat_w_world.torch.clone(),
        "renderer_transform_xyz_xyzw_opengl": transform[0].clone(),
        "sensor_frame": camera._frame.torch.clone(),
        "sensor_clock_s": to_torch(camera._timestamp).clone(),
        "sensor_last_update_clock_s": to_torch(camera._timestamp_last_update).clone(),
        "sensor_outdated": to_torch(camera._is_outdated).clone(),
    }
    widths = {"cached_camera_position": 3, "cached_camera_quaternion_xyzw_world": 4,
              "renderer_transform_xyz_xyzw_opengl": 7}
    for name, value in result.items():
        expected = (count, widths[name]) if name in widths else (count,)
        if tuple(value.shape) != expected or not torch.isfinite(value).all():
            raise ValueError("Invalid cached camera field: " + name)
    result["cached_camera_position"] -= origins
    result["renderer_transform_xyz_xyzw_opengl"][:, :3] -= origins
    return result
