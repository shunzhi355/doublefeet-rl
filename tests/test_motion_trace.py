import json

import numpy as np
import pytest
from tools.motion_trace import FRAME_WIDTHS, REQUIRED, export_motion_trace, validate_destination

torch = pytest.importorskip("torch")


def buffers():
    history = {name: torch.arange(12, dtype=torch.float32).reshape(6, 2)
               for name in REQUIRED}
    history["first_active"] = torch.ones(6, 2, dtype=torch.bool)
    history["q"] = torch.zeros(6, 2, 10)
    mask = torch.ones(6, 2, dtype=torch.bool)
    mask[0] = False
    return history, mask


def test_exact_buffers_rng_and_inputs_preserved(tmp_path):
    history, mask = buffers()
    history["first_active"][4:, 1] = False
    mask[4:, 1] = False
    before = {k: v.clone() for k, v in history.items()}
    state = torch.get_rng_state().clone()
    path = tmp_path / "trace.npz"
    result = export_motion_trace(path, history, mask, 0.02, {"seed": 213})
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(before[k], history[k]) for k in history)
    assert result["samples"] == 6 and result["num_envs"] == 2
    assert result["step_dt_s"] == 0.02 and result["accepted"] is False
    assert result["protected_history_and_mask_unchanged"] is True
    assert result["cpu_torch_rng_unchanged"] is True
    with np.load(path, allow_pickle=False) as data:
        assert all(np.array_equal(data[k], history[k].numpy()) for k in history)
        assert np.array_equal(data["quality_mask"], mask.numpy())
        meta = json.loads(data["metadata_utf8"].tobytes().decode())
        assert meta["evaluation"] == {"seed": 213}
        assert meta["physics_rate_trace"] is False
        assert meta["full_state_trace"] is False


@pytest.mark.parametrize("dt", [0, -0.02, float("nan"), float("inf")])
def test_invalid_step_rejected(tmp_path, dt):
    history, mask = buffers()
    with pytest.raises(ValueError):
        export_motion_trace(tmp_path / "bad.npz", history, mask, dt, {})
    assert not (tmp_path / "bad.npz").exists()


@pytest.mark.parametrize("kind", ["missing", "shape", "nan", "mask", "episode", "reserved"])
def test_invalid_buffers_rejected_before_file_creation(tmp_path, kind):
    history, mask = buffers()
    if kind == "missing":
        history.pop("yaw_error")
    elif kind == "shape":
        history["q"] = torch.zeros(5, 2, 10)
    elif kind == "nan":
        history["yaw_error"][0, 0] = float("nan")
    elif kind == "mask":
        mask = mask.float()
    elif kind == "episode":
        history["first_active"][3, 1] = False
    else:
        history["quality_mask"] = mask
    with pytest.raises(ValueError):
        export_motion_trace(tmp_path / "bad.npz", history, mask, 0.02, {})
    assert not (tmp_path / "bad.npz").exists()


def test_destination_and_no_overwrite(tmp_path):
    history, mask = buffers()
    path = tmp_path / "trace.npz"
    validate_destination(path, tmp_path / "report.json")
    with pytest.raises(ValueError):
        validate_destination(tmp_path / "sub/trace.npz", tmp_path / "report.json")
    with pytest.raises(ValueError):
        validate_destination(tmp_path / "trace.pt", tmp_path / "report.json")
    export_motion_trace(path, history, mask, 0.02, {})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        validate_destination(path, tmp_path / "report.json")
    with pytest.raises(ValueError):
        export_motion_trace(path, history, mask, 0.02, {})
    assert path.read_bytes() == original


def test_mutated_history_is_detected(tmp_path, monkeypatch):
    history, mask = buffers()
    save = np.savez_compressed

    def corrupt(stream, **arrays):
        arrays["yaw_error"][0, 0] += 1
        save(stream, **arrays)

    monkeypatch.setattr(np, "savez_compressed", corrupt)
    with pytest.raises(RuntimeError, match="modified a metric buffer"):
        export_motion_trace(tmp_path / "corrupt.npz", history, mask, 0.02, {})


def test_optional_frame_buffers_are_complete_labeled_and_never_change_old_default(tmp_path):
    history, mask = buffers()
    original = {k: v.clone() for k, v in history.items()}
    for name, width in FRAME_WIDTHS.items():
        history[name] = torch.zeros(6, 2, width)
    history["frame_root_quaternion_xyzw"][..., 3] = 1
    path = tmp_path / "frames.npz"
    export_motion_trace(path, history, mask, .02, {})
    with np.load(path, allow_pickle=False) as raw:
        meta = json.loads(raw["metadata_utf8"].tobytes())
        assert meta["frame_state_trace"] and not meta["full_state_trace"]
        assert not meta["physics_rate_trace"]
        assert all(np.array_equal(raw[k], value.numpy()) for k, value in original.items())
    history.pop("frame_gravity_b")
    with pytest.raises(ValueError, match="all cached buffers"):
        export_motion_trace(tmp_path / "missing_frame.npz", history, mask, .02, {})


def test_rng_draw_is_detected(tmp_path, monkeypatch):
    history, mask = buffers()
    save = np.savez_compressed

    def draw(stream, **arrays):
        torch.rand(1)
        save(stream, **arrays)

    monkeypatch.setattr(np, "savez_compressed", draw)
    with pytest.raises(RuntimeError, match="modified CPU Torch RNG"):
        export_motion_trace(tmp_path / "rng.npz", history, mask, 0.02, {})
