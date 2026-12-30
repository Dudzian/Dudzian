"""R20 independent boundary cases; no native vault, network, or LightGBM."""

import multiprocessing
import builtins
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import Mock, PropertyMock, call

import pytest

from tests.update import winvault_gate as gate
from tests.update import winvault_probe as probe


TOKEN = bytes(range(32))


@pytest.mark.skipif(os.name != "posix", reason="actual Linux pipe")
@pytest.mark.parametrize(
    ("payload", "close", "accepted"),
    [
        (probe._ACK, True, True),
        (b"", True, False),
        (b"\x02", True, False),
        (probe._ACK * 2, True, False),
        (probe._ACK + b"\x00", True, False),
        (probe._ACK, False, False),
    ],
)
def test_actual_ack_requires_exact_byte_and_eof(payload, close, accepted):
    reader, writer = probe._channel(multiprocessing.get_context("spawn"))
    try:
        if payload:
            probe._write(writer, payload)
        if close:
            writer.close()
        if accepted:
            probe._read_ack(reader, time.monotonic() + 0.1)
        else:
            with pytest.raises(ValueError):
                probe._read_ack(reader, time.monotonic() + 0.05)
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, OSError])
def test_ack_transport_interruption_never_authorizes(monkeypatch, error):
    monkeypatch.setattr(probe, "_read", Mock(side_effect=error("private")))
    with pytest.raises(error):
        probe._read_ack(Mock(), time.monotonic() + 1)


def _synthetic_ack_worker(flag, action, expected, writer, key, permit, deadline):
    try:
        probe._send_frame(writer, TOKEN)
    finally:
        writer.close()
    try:
        probe._read_ack(permit, deadline)
        with flag.get_lock():
            flag.value += 1
    finally:
        permit.close()


@pytest.mark.skipif(os.name != "posix", reason="actual Linux spawn")
@pytest.mark.parametrize("ack", [probe._ACK, b"\x02", probe._ACK * 2])
def test_actual_spawn_ack_decides_synthetic_mutation(monkeypatch, capsys, ack):
    ctx = multiprocessing.get_context("spawn")
    flag = ctx.Value("i", 0)
    monkeypatch.setattr(probe, "_worker", _synthetic_ack_worker)
    if ack != probe._ACK:

        def malformed(job, state, deadline):
            job.may_write = True
            probe._write(job.permit_writer, ack)
            job.close("permit_writer")

        monkeypatch.setattr(probe, "_approve", malformed)
    state = probe._RunState()
    witness = [bytes(32), bytes(32)]
    if ack == probe._ACK:
        probe._batch(ctx, flag, "write", witness, state=state)
    else:
        with pytest.raises(ValueError):
            probe._batch(ctx, flag, "write", witness, state=state)
    assert flag.value == int(ack == probe._ACK)
    assert witness[0] == TOKEN and state.cleanup_safe and not state.unreaped
    assert ("VAULT_IPC_COMPLETE write" in capsys.readouterr().out) == (ack == probe._ACK)


@pytest.mark.skipif(os.name != "posix", reason="actual POSIX signal")
def test_repeated_sigint_deferred_until_worker_accounting():
    state = probe._RunState()
    previous = signal.getsignal(signal.SIGINT)
    with probe._defer_interrupts(state):
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)
        assert state.interrupted
    assert signal.getsignal(signal.SIGINT) == previous


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, OSError])
def test_ack_send_error_preserves_witness_and_blocks_cleanup(monkeypatch, error):
    job = probe._Job(permit_writer=Mock())
    state = probe._RunState(jobs=[job])
    monkeypatch.setattr(probe, "_write", Mock(side_effect=error("private")))
    with pytest.raises(error):
        probe._approve(job, state, time.monotonic() + 1)
    assert job.may_write and not state.cleanup_safe
    assert job.permit_writer is None


def test_interrupted_close_retries_and_denies():
    endpoint = Mock()
    endpoint.close.side_effect = [KeyboardInterrupt("private"), None]
    job = probe._Job(reader=endpoint)
    job.close("reader")
    assert job.reader is None and job.failures == ["CLOSE"]
    assert endpoint.close.call_count == 2


@pytest.mark.parametrize("name", ["join", "terminate", "kill", "close"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, OSError])
def test_reap_fault_matrix_tries_remaining_operations(name, error):
    proc = Mock()
    type(proc).exitcode = PropertyMock(side_effect=[None, None, 0])
    getattr(proc, name).side_effect = error("private")
    job = probe._Job(proc=proc, start_attempted=True)
    status, operations_ok, reaped, closed = probe._finish(proc, time.monotonic(), job)
    assert status is None and operations_ok == (name == "close") and reaped
    assert job.exit_status == 0
    assert proc.terminate.called and proc.kill.called
    assert proc.join.call_count == 3
    assert closed == (name != "close")


@pytest.mark.parametrize(
    "fault", ["first-reader-close", "first-join", "first-terminate", "first-kill"]
)
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_interrupted_first_worker_still_accounts_for_second(monkeypatch, capsys, fault, error):
    ctx = Mock()
    first, second = Mock(), Mock()
    type(first).exitcode = PropertyMock(return_value=None)
    type(second).exitcode = PropertyMock(return_value=None)
    ctx.Process.side_effect = [first, second]
    first_reader, second_reader = Mock(), Mock()
    channels = [(first_reader, Mock()), (Mock(), Mock()), (second_reader, Mock()), (Mock(), Mock())]
    monkeypatch.setattr(probe, "_write", Mock())
    monkeypatch.setattr(probe, "_channel", Mock(side_effect=channels))
    monkeypatch.setattr(probe, "_receive", Mock(return_value="NO_EOF"))
    if fault == "first-reader-close":
        first_reader.close.side_effect = error("private")
    else:
        getattr(first, fault.removeprefix("first-")).side_effect = error("private")
    state = probe._RunState()
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "read", [TOKEN, bytes(32)], 2, state=state)
    assert len(state.jobs) == 2 and state.unreaped
    assert second_reader.close.called
    assert first.terminate.called and first.kill.called
    assert second.join.called and second.terminate.called and second.kill.called
    assert not first.close.called and not second.close.called
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("VAULT_IPC_FAIL read UNRESOLVED") == 2
    assert not any("private" in line for line in lines)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_start_interruption_without_pid_remains_unresolved(monkeypatch, error, capsys):
    ctx = Mock()
    proc = ctx.Process.return_value
    proc.start.side_effect = error("private")
    proc.exitcode = None
    monkeypatch.setattr(probe, "_channel", lambda ctx: (Mock(), Mock()))
    state = probe._RunState()
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "empty", [TOKEN, bytes(32)], state=state)
    assert state.unreaped and not state.jobs[0].started
    assert proc.terminate.called and proc.kill.called and not proc.close.called
    assert "VAULT_IPC_FAIL empty UNRESOLVED" in capsys.readouterr().out


def test_marker_interruption_denies_after_reap(monkeypatch):
    ctx = Mock()
    proc = ctx.Process.return_value
    proc.exitcode = 0
    monkeypatch.setattr(probe, "_channel", lambda ctx: (Mock(), Mock()))
    monkeypatch.setattr(probe, "_write", Mock())
    monkeypatch.setattr(probe, "_receive", Mock(return_value=None))

    def interrupt_exit(*args, **kwargs):
        if args[:1] == ("VAULT_EXIT",):
            raise KeyboardInterrupt("private")
        return builtins.print(*args, **kwargs)

    monkeypatch.setattr(probe, "print", interrupt_exit, raising=False)
    state = probe._RunState()
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "empty", [TOKEN, bytes(32)], state=state)
    assert state.interrupted and not state.unreaped
    assert proc.close.called


def test_confirmed_mutator_exit_allows_cleanup_despite_close_fault():
    job = probe._Job(start_attempted=True, may_write=True, exit_status=1, failures=["CLOSE"])
    state = probe._RunState(jobs=[job])
    assert state.cleanup_safe and not state.unreaped
    assert job.failures  # Qualification still denied.


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, OSError])
def test_vault_after_ack_interruption_uses_unresolved_exit(monkeypatch, capsys, error):
    monkeypatch.setattr(probe, "_authorize", Mock())
    seen = []

    def batch(ctx, service, action, witness, *, state=None):
        seen.append(action)
        if action == "write":
            state.jobs.append(probe._Job(start_attempted=True, may_write=True))
            raise error("private")

    monkeypatch.setattr(probe, "_batch", batch)
    with pytest.raises(probe._UnreapedWorker):
        probe._vault()
    assert seen == ["empty", "write"]
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["VAULT_IPC_FAIL cleanup UNRESOLVED"]


def test_bounded_supervisor_accepts_only_complete_direct_exit(tmp_path):
    result = gate._bounded_child(
        [sys.executable, "-B", "-c", "import sys; sys.stdout.write('fixed\\n')"],
        tmp_path,
        os.environ.copy(),
        timeout=1,
    )
    assert result.returncode == 0 and result.stdout == b"fixed\n" and result.stderr == b""


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_bounded_supervisor_rejects_excess_output(tmp_path, stream):
    script = f"import sys; sys.{stream}.write('x'*{gate._CAPTURE_LIMIT + 1}); sys.{stream}.flush()"
    with pytest.raises(RuntimeError):
        gate._bounded_child([sys.executable, "-B", "-c", script], tmp_path, os.environ.copy(), 1)


@pytest.mark.skipif(os.name != "posix", reason="actual Linux process inheritance")
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_bounded_supervisor_rejects_inherited_open_stream(tmp_path, stream):
    # The direct process exits; its descendant holds an inherited capture fd.
    script = (
        "import subprocess,sys; "
        "subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(0.7)'],"
        f"{stream}=getattr(sys,'{stream}')); "
        "sys.exit(0)"
    )
    started = time.monotonic()
    with pytest.raises(RuntimeError):
        gate._bounded_child([sys.executable, "-B", "-c", script], tmp_path, os.environ.copy(), 0.12)
    assert time.monotonic() - started < 0.6


def test_stop_child_retries_after_interruptions():
    child = Mock()
    child.poll.return_value = None
    child.terminate.side_effect = KeyboardInterrupt("private")
    child.wait.side_effect = [KeyboardInterrupt("private"), 1]
    assert gate._stop_child(child)
    assert child.terminate.called and child.kill.called
    assert child.wait.call_args_list == [call(timeout=gate._STOP_SECONDS)] * 2


def test_supervisor_interrupt_stops_owned_process(monkeypatch, tmp_path):
    original = gate._OwnedPopen
    original_sleep = gate.time.sleep
    created = []

    def launch(*args, **kwargs):
        proc = original(*args, **kwargs)
        created.append(proc)
        return proc

    monkeypatch.setattr(gate, "_OwnedPopen", launch)
    interrupted = False

    def interrupt_once(seconds):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("private")
        original_sleep(seconds)

    monkeypatch.setattr(gate.time, "sleep", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        gate._bounded_child(
            [sys.executable, "-B", "-c", "import time; time.sleep(2)"],
            Path(tmp_path),
            os.environ.copy(),
            1,
        )
    assert len(created) == 1 and created[0].poll() is not None
