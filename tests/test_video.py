from types import SimpleNamespace

import pytest

from doublefeet_rl.video import VideoWriter


def encoder(monkeypatch, code=0):
    state = {"chunks": [], "args": None}

    def start(args, **kwargs):
        state["args"] = args
        assert "shell" not in kwargs
        return SimpleNamespace(
            stdin=SimpleNamespace(write=lambda b: state["chunks"].append(b) or len(b),
                                  close=lambda: None),
            wait=lambda **kw: code, poll=lambda: code, kill=lambda: None,
        )
    monkeypatch.setattr("doublefeet_rl.video.subprocess.Popen", start)
    return state


def test_streaming_writer_preserves_frames_and_checks_encoder_exit(tmp_path, monkeypatch):
    state = encoder(monkeypatch)
    writer = VideoWriter(tmp_path / "replay.mp4", 2, 2, 25)
    for value in (7, 9):
        writer.write(bytes([value]) * 12)
    writer.close()
    writer.close()
    assert writer.frames == 2
    assert state["chunks"] == [bytes([7]) * 12, bytes([9]) * 12]
    assert "-n" in state["args"] and "libx264" in state["args"]
    assert writer.log.closed
    with pytest.raises(ValueError):
        writer.write(bytes(12))


def test_writer_rejects_partial_frames_and_reports_codec_failure(tmp_path, monkeypatch):
    encoder(monkeypatch, code=1)
    writer = VideoWriter(tmp_path / "replay.mp4", 2, 2, 25)
    with pytest.raises(ValueError):
        writer.write(bytes(11))
    with pytest.raises(RuntimeError, match="encoder exited 1"):
        writer.close()
    assert writer.log.closed


def test_writer_refuses_existing_video(tmp_path):
    output = tmp_path / "replay.mp4"
    output.touch()
    with pytest.raises(FileExistsError):
        VideoWriter(output, 2, 2, 25)


def test_abort_closes_log_even_when_pipe_is_broken(tmp_path, monkeypatch):
    encoder(monkeypatch)
    writer = VideoWriter(tmp_path / "replay.mp4", 2, 2, 25)

    def broken_close():
        raise BrokenPipeError("encoder already exited")

    writer.process.stdin.close = broken_close
    writer.abort()
    assert writer.closed and writer.log.closed
