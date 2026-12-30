"""Real Linux launch and worker authorization boundaries."""

import inspect
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest

from tests.update import winvault_gate as gate
from tests.update import winvault_probe as probe


_ENTRY = (
    "from pathlib import Path; import sys; "
    "from tests.update.winvault_gate import _await_launch_grant; "
    "_await_launch_grant(); Path(sys.argv[1]).touch()"
)


def _command(marker):
    return [sys.executable, "-B", "-c", _ENTRY, str(marker)]


def _grant_line():
    lines, first = inspect.getsourcelines(gate._capture_child)
    grant = next(i for i, line in enumerate(lines) if line.strip() == "_grant_launch(child)")
    assert lines[grant - 1].strip() == "check_time()"
    return first + grant - 1


@pytest.mark.skipif(os.name != "posix", reason="Linux process boundary")
@pytest.mark.parametrize("job", gate.JOBS)
def test_expired_deadline_never_grants(job, tmp_path):
    marker = tmp_path / "entered"
    grant_line = _grant_line()
    delayed = []

    def trace(frame, event, arg):
        if (
            frame.f_code is gate._capture_child.__code__
            and event == "line"
            and frame.f_lineno == grant_line
        ):
            time.sleep(0.08)
            delayed.append(True)
        return trace

    sys.settrace(trace)
    try:
        with pytest.raises(RuntimeError):
            gate._bounded_child(
                _command(marker), Path.cwd(), dict(os.environ, GITHUB_JOB=job), 0.05
            )
    finally:
        sys.settrace(None)
    assert delayed and not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="Linux process boundary")
@pytest.mark.parametrize("job", gate.JOBS)
def test_recorded_reader_error_never_grants(job, tmp_path):
    marker = tmp_path / "entered"
    original = gate._OwnedPopen
    thread_start = threading.Thread.start
    observed = []

    class BrokenStream:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size):
            raise OSError("synthetic read error")

        def close(self):
            self.stream.close()

    class Child(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stdout = BrokenStream(self.stdout)

    def start(thread):
        broken = isinstance(thread._args[1], BrokenStream)
        thread_start(thread)
        if broken:
            thread.join(2)
            assert not thread.is_alive()

    original_grant = gate._grant_launch

    def grant(child):
        observed.append(True)
        original_grant(child)

    with patch.object(gate, "_OwnedPopen", Child), patch.object(threading.Thread, "start", start):
        with patch.object(gate, "_grant_launch", grant):
            with pytest.raises(RuntimeError):
                gate._bounded_child(
                    _command(marker), Path.cwd(), dict(os.environ, GITHUB_JOB=job), 2
                )
    assert not observed and not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="Linux pipe boundary")
@pytest.mark.parametrize("data", [b"", b"\x01"])
def test_open_stdin_denies_without_abort(data, tmp_path):
    marker = tmp_path / "entered"
    script = (
        "import sys; from pathlib import Path; "
        "from tests.update import winvault_gate as g; "
        "g._LAUNCH_WAIT_SECONDS=.05; g._await_launch_grant(); Path(sys.argv[1]).touch()"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", script, str(marker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        child.stdin.write(data)
        child.stdin.flush()
        assert child.wait(timeout=3) == 1
        assert not marker.exists()
        assert b"Fatal Python error" not in child.stderr.read()
    finally:
        child.stdin.close()


def _synthetic_worker(service, action, expected, writer, key, permit, deadline):
    Path(service).touch()
    probe._send_frame(writer, expected)
    writer.close()


@pytest.mark.skipif(os.name != "posix", reason="Linux spawn boundary")
@pytest.mark.parametrize("job", gate.JOBS)
def test_spawn_cleanup_waits_for_confirmed_start(job, tmp_path, monkeypatch, capsys):
    marker = tmp_path / job
    monkeypatch.setattr(probe, "_worker", _synthetic_worker)
    monkeypatch.setattr(probe, "_BATCH_SECONDS", 0.3)
    process = multiprocessing.get_context("spawn").Process
    original_start = process.start

    def interrupted_start(self):
        original_start(self)
        raise KeyboardInterrupt("after child creation")

    with patch.object(process, "start", interrupted_start):
        with pytest.raises(ValueError):
            probe._batch(
                multiprocessing.get_context("spawn"), str(marker), "cleanup", [b"x" * 32, b"y" * 32]
            )
    assert not marker.exists()
    assert "VAULT_COMPLETE cleanup" not in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="Linux spawn boundary")
@pytest.mark.parametrize("job", gate.JOBS)
def test_spawn_cleanup_with_grant(job, tmp_path, monkeypatch, capsys):
    marker = tmp_path / job
    monkeypatch.setattr(probe, "_worker", _synthetic_worker)
    probe._batch(
        multiprocessing.get_context("spawn"), str(marker), "cleanup", [b"x" * 32, b"y" * 32]
    )
    assert marker.exists()
    assert "VAULT_COMPLETE cleanup" in capsys.readouterr().out
