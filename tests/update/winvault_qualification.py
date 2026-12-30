"""Synthetic IPC qualification. All simulated state lives in one temporary directory."""

from contextlib import redirect_stdout
import io
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from tests.update import winvault_probe as probe
from tests.update.winvault_gate import authorize, require


def _transport(ctx):
    completed = []
    for message, keep_open, allowed in (
        (b"GO", False, True),
        (b"G", False, False),
        (b"GOGO", False, False),
        (b"", False, False),
        (b"GO", True, False),
    ):
        reader, writer = probe._channel(ctx)
        entered = []
        try:
            require(probe._read(reader, 1) is None)
            if message:
                probe._write(writer, message)
            if not keep_open:
                writer.close()
            try:
                probe._gated_worker(entered.append, reader, (), (True,), time.monotonic() + 0.25)
            except SystemExit as exc:
                require(exc.code == 1 and not allowed)
            require(entered == ([True] if allowed else []))
        finally:
            writer.close()
            reader.close()
        completed.append((message, keep_open, allowed))
    return completed


def _native_pipe(ctx):
    api = probe._winapi
    reader, writer = probe._channel(ctx)
    try:
        # A byte-mode NOWAIT client must return without a draining peer.
        # Windows can accept a prefix or report that the pipe is full.
        block = bytes(65536)
        probe._write(writer, b"Q")
        used = 1
        while used < 4 * len(block):
            try:
                count, status = api.WriteFile(writer.fileno(), block, False)
            except OSError as exc:
                require(exc.winerror == api.ERROR_NO_DATA)
                break
            require(status == 0 and 0 <= count <= len(block))
            used += count
            if count != len(block):
                break
        require(used < 4 * len(block) and probe._read(reader, 1) == b"Q")
    finally:
        writer.close()
        reader.close()
    completed = ["nowait"]
    reader, writer = probe._channel(ctx)
    try:
        process = api.GetCurrentProcess()
        duplicate = probe._WindowsEndpoint()
        try:
            duplicate.open(
                api.DuplicateHandle,
                process,
                writer.fileno(),
                process,
                0,
                False,
                api.DUPLICATE_SAME_ACCESS,
            )
            probe._write(writer, b"GO")
            writer.close()
            require(probe._fill(reader, 3, time.monotonic() + 0.1) == (b"GO", False))
        finally:
            duplicate.close()
        require(probe._read(reader, 1) == b"")
        require(writer._state == duplicate._state == probe._WindowsEndpoint.CLOSED)
    finally:
        writer.close()
        reader.close()
    completed.append("duplicate")
    return completed


def _redaction():
    from tests.update.winvault_gate import evidence

    capture = io.StringIO()
    with redirect_stdout(capture):
        try:
            evidence(
                "winvault",
                subprocess.CompletedProcess([], 1, b"synthetic-private", b"fixture-error"),
            )
        except RuntimeError:
            pass
        else:
            require(False)
    require(not capture.getvalue())
    return "redaction"


def _worker(directory, phase, expected, connection, key, permit, deadline):
    path = Path(directory)
    try:
        (path / (phase + ".entered")).touch()
        if phase == "write":
            packet = probe._witness("e" * 64, key)
            probe._send_frame(connection, packet)
            probe._read_ack(permit, deadline)
            (path / "owned").write_bytes(packet)
        else:
            require((path / "owned").read_bytes() == expected)
            if phase == "cleanup":
                (path / "owned").unlink()
            probe._send_frame(connection, expected)
    finally:
        connection.close()
        if permit is not None:
            permit.close()


def _exit_waiting(target, reader, inherited, args, deadline):
    read = probe._read

    def observe(endpoint, size):
        require(read(endpoint, size) is None)
        os._exit(9)

    with patch.object(probe, "_read", observe):
        probe._gated_worker(target, reader, inherited, args, deadline)


def _refused(operation):
    try:
        operation()
    except ValueError:
        return
    require(False)


def _sequence(ctx, root, signum):
    state = probe._RunState()
    witness = [bytes(32), bytes(32)]
    key = witness[1]
    packet = probe._witness("e" * 64, key)
    write = probe._write

    def batch(phase, count=1):
        probe._batch(ctx, str(root), phase, witness, count, state=state)

    def checked_write(endpoint, data):
        if data == probe._ACK:
            require(state.jobs[-1].may_write and not state.cleanup_safe and witness[0] == packet)
        if data == probe._START_GRANT and state.jobs[-1].may_delete:
            require(state.jobs[0].exit_status == 0 and not state.cleanup_safe)
        write(endpoint, data)

    with patch.object(probe, "_worker", _worker), patch.object(probe, "_write", checked_write):
        batch("write")
        require(state.jobs[0].exit_status == 0 and (root / "owned").read_bytes() == packet)
        # Interpose only on the first reader's constructor. The production grant
        # and reap use the actual OS process, after the waiting worker has exited.
        process = ctx.Process

        def construct(*, target, args):
            if len(state.jobs) != 2:
                return process(target=target, args=args)
            child = process(target=_exit_waiting, args=args)

            class Observed:
                def start(self):
                    child.start()
                    child.join(8)
                    require(child.exitcode == 9)

                def __getattr__(self, attr):
                    return getattr(child, attr)

            return Observed()

        with patch.object(ctx, "Process", construct):
            _refused(lambda: batch("read", 2))
        require([job.exit_status for job in state.jobs] == [0, 9, 0])
        require(state.jobs[1].failures == ["START", "MISSING"] and not state.jobs[2].failures)
        require(not state.interrupted)
        require((root / "read.entered").is_file() and state.cleanup_safe)
        with probe._defer_interrupts(state):
            signal.raise_signal(signum)
            require(state.interrupted)
            _refused(lambda: batch("restart"))
            restart = state.jobs[-1]
            require(restart.exit_status == 1 and restart.failures == ["START", "MISSING"])
            require(not (root / "restart.entered").exists())
            _refused(lambda: batch("cleanup"))
        require(state.jobs[-1].may_delete and state.jobs[-1].exit_status == 0)
        require(
            not state.jobs[-1].failures and not state.unreaped and not (root / "owned").exists()
        )
    return signum.name


def _delivery(ctx, root, case):
    state = probe._RunState()
    token = bytes(32)
    (root / "owned").write_bytes(token)
    write = probe._write
    start = ctx.Process.start
    sent = []

    def interrupted(child):
        start(child)
        if case == "start":
            raise KeyboardInterrupt

    def deliver(endpoint, data):
        require(data == probe._START_GRANT and not sent)
        sent.append(data)
        write(endpoint, b"G" if case == "partial" else data)
        raise OSError("synthetic transport refusal")

    with patch.object(probe, "_worker", _worker), patch.object(ctx.Process, "start", interrupted):
        with patch.object(probe, "_write", deliver):
            _refused(lambda: probe._batch(ctx, str(root), "read", [token, token], state=state))
    (job,) = state.jobs
    expected = ["START", "MISSING"] if case == "partial" else ["START"]
    require(job.failures == expected and not state.unreaped and job.exit_status is not None)
    require(state.interrupted == (case == "start"))
    require(job.started == (case != "start"))
    if case == "partial":
        require(job.exit_status == 1)
    require(len(sent) == int(case != "start"))
    require((root / "read.entered").exists() == (case == "ambiguous"))
    if case == "ambiguous":
        require(job.exit_status == 0)
    return case


def _held_writer(directory, phase, expected, connection, key, permit, deadline):
    # Finish witness/ACK and close the result pipe, but remain a live mutator.
    _worker(directory, phase, expected, connection, key, permit, deadline)
    while not (Path(directory) / "release").exists():
        require(time.monotonic() < deadline)
        time.sleep(0.01)


def _unsettled(ctx, root):
    writer = probe._Job()
    state = probe._RunState(jobs=[writer])
    witness = [bytes(32), os.urandom(32)]
    expected = probe._witness("e" * 64, witness[1])
    owned = root / "owned"
    entered = root / "cleanup.entered"
    deadline = time.monotonic() + probe._BATCH_SECONDS
    sent = []
    write = probe._write

    def observe(endpoint, data):
        sent.append(data)
        write(endpoint, data)

    grant = probe._grant_worker
    decisions = []

    def observe_grant(job, current, action, limit):
        require(
            current is state and action == "cleanup" and job.started and job.proc.pid is not None
        )
        require(not job.failures and not state.interrupted and time.monotonic() < limit)
        before = (writer.exit_status, state.cleanup_safe)
        try:
            grant(job, current, action, limit)
        except ValueError:
            require(time.monotonic() < limit)
            decisions.append((*before, False))
            raise
        decisions.append((*before, True))

    def cleanup():
        with (
            patch.object(probe, "_worker", _worker),
            patch.object(probe, "_write", observe),
            patch.object(probe, "_grant_worker", observe_grant),
        ):
            probe._batch(ctx, str(root), "cleanup", witness, state=state)

    try:
        with patch.object(probe, "_worker", _held_writer):
            probe._start(writer, ctx, str(root), "write", witness, deadline, state)
        require(writer.started and not writer.failures)
        require(
            probe._receive(
                writer.reader,
                "write",
                witness,
                deadline,
                lambda: probe._approve(writer, state, deadline),
            )
            is None
        )
        require(writer.may_write and writer.exit_status is None and writer.proc.is_alive())
        require(state.unreaped and not state.cleanup_safe and witness[0] == expected)
        require(owned.read_bytes() == expected)
        _refused(cleanup)
        require(decisions == [(None, False, False)])
        denied = state.jobs[-1]
        require(denied.started and denied.exit_status == 1 and not denied.may_delete)
        require(denied.failures == ["START", "MISSING"] and not state.interrupted)
        require(not sent and not entered.exists() and owned.read_bytes() == expected)
        require(writer.proc.is_alive() and writer.exit_status is None and not state.cleanup_safe)
    finally:
        writer.close("reader")
        writer.close("permit_writer")
        try:
            (root / "release").touch()
        finally:
            outcome = probe._settle(writer, deadline)
    require(outcome == (0, True) and writer.exit_status == 0 and not writer.failures)
    require(
        state.cleanup_safe and not state.unreaped and owned.read_bytes() == witness[0] == expected
    )
    cleanup()
    require(decisions == [(None, False, False), (0, True, True)])
    deleted = state.jobs[-1]
    require(deleted.may_delete and deleted.exit_status == 0 and not deleted.failures)
    require(sent == [probe._START_GRANT] and entered.is_file() and not owned.exists())
    require(not state.unreaped and state.cleanup_safe)
    return "unsettled-then-clean"


def _ambiguous_close(ctx):
    api = probe._winapi
    close = api.CloseHandle
    reader, writer = probe._channel(ctx)
    attempts = []
    completed = []
    try:
        number = writer.fileno()

        def close_then_fail(handle):
            attempts.append(handle)
            # Never forward a second close, even if the implementation regresses.
            require(attempts == [number])
            close(handle)
            completed.append(handle)
            raise OSError("synthetic loss of close result")

        job = probe._Job(writer=writer)
        with patch.object(probe, "_winapi", SimpleNamespace(CloseHandle=close_then_fail)):
            job.close("writer")
            require(job.failures == ["CLOSE"] and job.writer is None)
            require(writer._state == probe._WindowsEndpoint.AMBIGUOUS)
            job.close("writer")
            _refused(writer.close)
            require(writer._state == probe._WindowsEndpoint.AMBIGUOUS)
            require(attempts == completed == [number])
        require(probe._read(reader, 1) == b"")
    finally:
        try:
            if not attempts and writer._state == probe._WindowsEndpoint.OWNED:
                writer.close()
        finally:
            reader.close()
    require(reader._state == probe._WindowsEndpoint.CLOSED)
    return "ambiguous-close"


def qualify():
    authorize("winvault")
    require(sys.platform == "win32" and probe._winapi is not None)
    ctx = multiprocessing.get_context("spawn")
    results = [*_transport(ctx), *_native_pipe(ctx), _redaction(), _ambiguous_close(ctx)]
    with redirect_stdout(io.StringIO()):
        for signum in (signal.SIGINT, signal.SIGBREAK):
            with tempfile.TemporaryDirectory() as directory:
                results.append(_sequence(ctx, Path(directory), signum))
        for case in ("partial", "ambiguous", "start"):
            with tempfile.TemporaryDirectory() as directory:
                results.append(_delivery(ctx, Path(directory), case))
        with tempfile.TemporaryDirectory() as directory:
            results.append(_unsettled(ctx, Path(directory)))
    return tuple(results)
