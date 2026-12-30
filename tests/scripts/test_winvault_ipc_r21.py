"""R21 ownership boundary controls; Linux tests use real processes and fds."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tests.update import winvault_gate as gate
from tests.update import winvault_probe as probe


@pytest.mark.skipif(os.name != "posix", reason="Linux fd model")
@pytest.mark.parametrize("phase", ["before", "during", "after"])
def test_ambiguous_close_never_reuses_raw_handle(monkeypatch, phase):
    raw = os.open("/dev/null", os.O_RDONLY)
    calls = []

    class WinAPI:
        @staticmethod
        def CloseHandle(handle):
            calls.append(handle)
            if phase in ("before", "during"):
                raise KeyboardInterrupt("injected before confirmed close")
            os.close(handle)

    class InterruptedEndpoint(probe._WindowsEndpoint):
        def __setattr__(self, key, value):
            if key == "_state" and value == self.CLOSED and phase == "after":
                raise KeyboardInterrupt("injected after raw close")
            super().__setattr__(key, value)

    monkeypatch.setattr(probe, "_winapi", WinAPI)
    endpoint = InterruptedEndpoint(raw)
    try:
        with pytest.raises(KeyboardInterrupt):
            endpoint.close()
        assert endpoint._state == endpoint.AMBIGUOUS
        if phase != "after":
            os.close(raw)  # Simulates exit of the sole owning process.
        foreign = os.open("/dev/null", os.O_RDONLY)
        if foreign != raw:
            os.dup2(foreign, raw)
            os.close(foreign)
        try:
            with pytest.raises(ValueError):
                endpoint.close()
            os.fstat(raw)  # The reused handle belongs to another resource.
            assert calls == [raw]
        finally:
            os.close(raw)
    except BaseException:
        # Close only fds still owned by this test, even when an assertion fails.
        try:
            os.fstat(raw)
        except OSError:
            pass
        else:
            os.close(raw)
        raise


def test_endpoint_creation_result_is_not_assumed_on_interrupt():
    endpoint = probe._WindowsEndpoint()
    with pytest.raises(KeyboardInterrupt):
        endpoint.open(Mock(side_effect=KeyboardInterrupt("during create")))
    assert endpoint._state == endpoint.AMBIGUOUS
    with pytest.raises(ValueError):
        endpoint.close()


@pytest.mark.skipif(os.name != "posix", reason="Linux fd model")
@pytest.mark.parametrize("boundary", ["handle_store", "owned_state"])
def test_creation_interrupt_after_kernel_handle_requires_owner_exit(boundary):
    raw = os.open("/dev/null", os.O_RDONLY)

    class InterruptedEndpoint(probe._WindowsEndpoint):
        def __setattr__(self, key, value):
            if (boundary == "handle_store" and key == "_handle" and value == raw) or (
                boundary == "owned_state" and key == "_state" and value == self.OWNED
            ):
                raise KeyboardInterrupt("after create before ownership confirmation")
            super().__setattr__(key, value)

    endpoint = InterruptedEndpoint()
    try:
        with pytest.raises(KeyboardInterrupt):
            endpoint.open(lambda: raw)
        assert endpoint._state == endpoint.AMBIGUOUS
        with pytest.raises(ValueError):
            endpoint.close()
        os.fstat(raw)
    finally:
        os.close(raw)  # Simulates process exit, the only safe release.


def test_job_does_not_repeat_ambiguous_windows_close(monkeypatch):
    endpoint = probe._WindowsEndpoint(123)
    api = Mock()
    api.CloseHandle.side_effect = KeyboardInterrupt("during close")
    monkeypatch.setattr(probe, "_winapi", api)
    job = probe._Job(reader=endpoint)
    job.close("reader")
    assert endpoint._state == endpoint.AMBIGUOUS
    assert api.CloseHandle.call_count == 1
    assert job.failures == ["CLOSE"]


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process")
def test_constructor_interrupt_after_fork_stops_owned_process(monkeypatch, tmp_path):
    marker = tmp_path / "mutated"
    pid_file = tmp_path / "pid"
    script = (
        "import pathlib; from tests.update import winvault_gate as gate; "
        "gate._await_launch_grant(); pathlib.Path(__import__('sys').argv[1]).write_text('BAD')"
    )
    base = gate._OwnedPopen

    class InterruptedPopen(base):
        def _execute_child(self, *args, **kwargs):
            super()._execute_child(*args, **kwargs)
            pid_file.write_text(str(self.pid))
            raise KeyboardInterrupt("after fork before Popen return")

    monkeypatch.setattr(gate, "_OwnedPopen", InterruptedPopen)
    with pytest.raises(KeyboardInterrupt):
        gate._bounded_child(
            [sys.executable, "-B", "-c", script, str(marker)],
            str(Path.cwd()),
            os.environ.copy(),
            timeout=1,
        )
    assert pid_file.exists()
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process")
@pytest.mark.parametrize("grant", [b"", b"\x02", b"\x01\x01", b"\x01"])
def test_launch_grant_requires_exact_byte_and_eof(tmp_path, grant):
    marker = tmp_path / "mutated"
    script = (
        "import pathlib; from tests.update import winvault_gate as gate; "
        "gate._await_launch_grant(); pathlib.Path(__import__('sys').argv[1]).write_text('OK')"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", script, str(marker)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = child.communicate(grant, timeout=3)
        assert not out
        assert marker.exists() == (grant == b"\x01")
        assert (child.returncode == 0) == (grant == b"\x01")
        if grant == b"\x01":
            assert not err
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=1)


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process")
def test_launch_grant_open_pipe_denies_entry(tmp_path):
    marker = tmp_path / "mutated"
    script = (
        "import pathlib; from tests.update import winvault_gate as gate; "
        "gate._LAUNCH_WAIT_SECONDS = 0.05; gate._await_launch_grant(); "
        "pathlib.Path(__import__('sys').argv[1]).write_text('BAD')"
    )
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", script, str(marker)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        child.stdin.write(b"\x01")
        child.stdin.flush()  # No EOF: the grant is still not authorized.
        child.wait(timeout=3)
        assert child.returncode != 0 and not marker.exists()
    finally:
        child.stdin.close()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=1)
