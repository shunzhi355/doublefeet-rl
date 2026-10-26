"""Post-evaluation export of buffers already used by the unchanged quality metrics.

No environment, policy or random generator is read or advanced here. This is a
50 Hz diagnostic, not a physics-rate contact audit or a new acceptance gate.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

REQUIRED = {
    "yaw_error", "yaw_rate", "roll", "q", "qdot", "target", "raw",
    "contact", "desired_contact", "first_active", "push_count", "push_delta",
    "tilt", "minimum_clearance", "speed_error",
}


def validate_destination(path, report_path):
    path, report_path = Path(path), Path(report_path)
    if path.suffix != ".npz" or path.resolve().parent != report_path.resolve().parent:
        raise ValueError("Motion trace must be an explicit .npz sibling of its report")
    if path.exists():
        raise FileExistsError("Refusing to overwrite a motion trace")


def export_motion_trace(path, history, quality_mask, step_dt, metadata):
    """Serialize existing post-step buffers only after all metric computation."""
    path = Path(path)
    if path.suffix != ".npz" or path.exists():
        raise ValueError("Need a new explicit .npz trace")
    if not math.isfinite(step_dt) or step_dt <= 0:
        raise ValueError("Need a finite positive policy step")
    if not REQUIRED <= history.keys() or "quality_mask" in history or "metadata_utf8" in history:
        raise ValueError("Missing required buffers or reserved array name")
    mask = quality_mask.detach().cpu().numpy()
    if mask.ndim != 2 or mask.dtype != np.bool_ or 0 in mask.shape:
        raise ValueError("Quality mask must be a nonempty boolean time-by-environment array")
    arrays = {name: value.detach().cpu().numpy() for name, value in history.items()}
    for name, value in arrays.items():
        if value.shape[:2] != mask.shape or value.dtype.kind not in "bifu":
            raise ValueError("Invalid trace shape or dtype: " + name)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite trace buffer: " + name)
    if arrays["first_active"].dtype != np.bool_ or arrays["first_active"].shape != mask.shape:
        raise ValueError("First-episode mask must be boolean time-by-environment")
    if np.any(mask & ~arrays["first_active"]):
        raise ValueError("Quality samples must belong to the first active episode")
    arrays["quality_mask"] = mask
    description = dict(
        schema_version=1, step_dt_s=step_dt, post_step_samples=True,
        sample_times="(index+1)*step_dt_s", first_episode_mask="first_active",
        quality_mask="quality_mask", yaw_frame="root_link body z, unchanged evaluator",
        command_yaw="yaw_rate-yaw_error", actual_joint_order="model action joint order",
        note="Existing buffers only; no sensor update, added physics query or actor input.",
        full_state_trace=False, physics_rate_trace=False, accepted=False,
        hardware_qualified=False, evaluation=metadata,
        arrays={name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in arrays.items()},
    )
    arrays["metadata_utf8"] = np.frombuffer(
        json.dumps(description, sort_keys=True, allow_nan=False).encode("utf-8"), dtype=np.uint8
    )
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size, samples=mask.shape[0], num_envs=mask.shape[1],
                step_dt_s=step_dt, accepted=False, hardware_qualified=False)
