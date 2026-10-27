import sys

import pytest
from tools.probe_robustness import main


@pytest.mark.parametrize("task", [
    "DoubleFeet-AlignedMemoryWalk-v6", "DoubleFeet-SupportYawMemoryWalk-v7",
    "DoubleFeet-SupportYaw15MemoryWalk-v8",
])
def test_probe_accepts_registered_training_tasks_before_native_imports(
        task, tmp_path, monkeypatch, capsys):
    # Existing output deliberately stops before simulator imports; an unknown task
    # would fail at argument parsing instead, exposing the round58 integration bug.
    output = tmp_path / "existing.json"
    output.touch()
    monkeypatch.setattr(sys, "argv", ["probe", "--task", task, "--output", str(output)])
    with pytest.raises(SystemExit):
        main()
    error = capsys.readouterr().err
    assert "Use a fresh output" in error
    assert "invalid choice" not in error
