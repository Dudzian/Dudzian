"""Synthetic session records only. Native entry requires the isolated job."""

from __future__ import annotations

import hmac
import importlib
import io
import logging
import multiprocessing
import os
import secrets
import signal
import struct
import sys
import time
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from multiprocessing.context import get_spawning_popen

if sys.platform == "win32":
    import _winapi
else:
    _winapi = None


def _require(condition) -> None:
    if not condition:
        raise ValueError("Incomplete probe evidence")


def _authorize() -> None:
    from tests.update.winvault_gate import authorize

    authorize("winvault")


def _witness(value, key):
    _require(isinstance(value, str) and len(value) == 64)
    _require(len(key) == 32)
    return hmac.digest(key, b"vault-probe-v1\0" + value.encode(), "sha256")


def _owned_cleanup(native, service, expected, key, observed=None, progress=None):
    _authorize()
    # WinVaultKeyring.delete_password also visits the compound name. The probe
    # never creates that second entry, so never issue a delete against it.
    raw = native._read_credential(service)
    if raw is not None:
        _require(raw["UserName"] == "owner")
        value = raw.value
        _require(hmac.compare_digest(_witness(value, key), expected))
        if observed is not None:
            observed.append(value)
        if progress is not None:
            progress[0] = "DELETE"
        native._delete_password(service)
    if progress is not None:
        progress[0] = "VERIFY_ABSENCE"
    _require(native._read_credential(service) is None)
    _require(native._read_credential("owner@" + service) is None)
    _require(native._read_credential("other@" + service) is None)


def _worker(
    service: str, action: str, expected: bytes, connection, key: bytes, permit=None, deadline=None
) -> None:
    _authorize()
    phase = "BACKEND"
    log = io.StringIO()
    values: list[str] = []
    failed = False
    try:
        logging.basicConfig(stream=log, force=True, level=logging.DEBUG)
        with redirect_stdout(log), redirect_stderr(log):
            from bot_core.security.license_keyring import read_existing_password

            keyring = importlib.import_module("keyring")
            native = importlib.import_module("keyring.backends.Windows").WinVaultKeyring()
            native.persist = "session"
            keyring.set_keyring(native)
            phase = "CHECK_EMPTY"
            if action == "empty":
                for prefix in ("", "owner@", "other@"):
                    _require(native._read_credential(prefix + service) is None)
                phase = "EMPTY_IPC"
                _send_frame(connection, expected)
            elif action == "cleanup":
                cleanup = ["OWNERSHIP"]
                try:
                    _owned_cleanup(native, service, expected, key, values, cleanup)
                finally:
                    phase = cleanup[0]
                phase = "CLEANUP_IPC"
                _send_frame(connection, expected)
            else:
                _require(action in ("write", "read", "restart"))
                if action == "write":
                    _require(read_existing_password(service, "owner") is None)
                    for prefix in ("", "owner@", "other@"):
                        _require(native._read_credential(prefix + service) is None)
                    original = secrets.token_hex(32)
                    values.append(original)
                    expected = _witness(original, key)
                    phase = "DEPOSIT_IPC"
                    _send_frame(connection, expected)
                    phase = "DEPOSIT_ACK"
                    _read_ack(permit, deadline)
                    phase = "CREATE"
                    native.set_password(service, "owner", original)
                phase = "READ"
                value = read_existing_password(service, "owner")
                if isinstance(value, str) and value:
                    values.append(value)
                _require(hmac.compare_digest(_witness(value, key), expected))
                if action == "write":
                    _require(value == original)
                phase = "OTHER_USER"
                _require(read_existing_password(service, "other") is None)
                phase = "DISABLED"
                disabled = importlib.import_module("keyring.backends.fail").Keyring()
                keyring.set_keyring(disabled)
                _require(read_existing_password(service, "owner") is None)
                if action != "write":
                    phase = "REPLY_IPC"
                    _send_frame(connection, expected)
    except BaseException:
        failed = True
    finally:
        try:
            if not failed:
                phase = "REDACTION"
            for secret in values:
                _require(secret not in log.getvalue())
                _require(all(secret not in item for item in (*sys.argv, *os.environ.values())))
        except BaseException:
            failed = True
        for endpoint in (connection, permit):
            if endpoint is not None and not _attempt(endpoint.close):
                failed = True
                phase = "CLOSE"
    if failed:
        print("VAULT_WORKER", phase, flush=True)
        raise SystemExit(1)


def _gated_worker(target, grant_reader, inherited, worker_args, deadline):
    try:
        # Fork inherits the parent's pipe ends. Drop them before waiting for
        # EOF. Spawn receives just the explicitly transferred child ends.
        for endpoint in inherited:
            endpoint.close()
        try:
            data, eof = _fill(grant_reader, len(_START_GRANT) + 1, deadline)
            _require(data == _START_GRANT and eof)
        finally:
            grant_reader.close()
        _require(time.monotonic() < deadline)
    except BaseException:
        raise SystemExit(1) from None
    target(*worker_args)


_START_GRANT = b"GO"
_BATCH_SECONDS = 45
_REAP_SECONDS = 5
_POLL_SECONDS = 0.01
_ACK = b"\x01"
_WITNESS_SIZE = 32
_HEADER = struct.Struct("!I")
_PIPE_NOWAIT = 0x01
_PIPE_REJECT_REMOTE_CLIENTS = 0x08


class _WindowsEndpoint:
    UNCREATED = "UNCREATED"
    OWNED = "OWNED"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    AMBIGUOUS = "AMBIGUOUS"

    def __init__(self, handle=None):
        self._handle = handle
        self._state = self.OWNED if handle is not None else self.UNCREATED

    def open(self, operation, *args):
        _require(self._state == self.UNCREATED)
        # A syscall may create a handle and then be interrupted before Python
        # receives its number. Only this isolated process can release it then.
        self._state = self.AMBIGUOUS
        self._handle = operation(*args)
        self._state = self.OWNED
        return self

    def fileno(self):
        _require(self._state == self.OWNED and self._handle is not None)
        return self._handle

    def close(self):
        if self._state in (self.UNCREATED, self.CLOSED):
            return
        try:
            _require(self._state == self.OWNED)
            self._state = self.CLOSING
            _winapi.CloseHandle(self._handle)
            self._state = self.CLOSED
            self._handle = None
        except BaseException:
            if self._state != self.CLOSED:
                self._state = self.AMBIGUOUS
            raise

    def __reduce__(self):
        # Duplicate into the child itself. A duplicate parked in the parent
        # would keep the pipe open if the child dies before unpickling it.
        popen = get_spawning_popen()
        _require(popen is not None)
        return type(self), (popen.duplicate_for_child(self.fileno()),)


def _windows_channel():
    # Byte mode (zero flags), synchronous handles and nonblocking pipe mode.
    api = _winapi
    name = rf"\\.\pipe\CryptoHunter-IPC-{secrets.token_hex(16)}"
    with ExitStack() as on_error:
        reader = _WindowsEndpoint()
        on_error.callback(reader.close)
        reader.open(
            api.CreateNamedPipe,
            name,
            api.PIPE_ACCESS_INBOUND | api.FILE_FLAG_FIRST_PIPE_INSTANCE,
            _PIPE_NOWAIT | _PIPE_REJECT_REMOTE_CLIENTS,
            1,
            0,
            4096,
            0,
            api.NULL,
        )
        writer = _WindowsEndpoint()
        on_error.callback(writer.close)
        writer.open(
            api.CreateFile, name, api.GENERIC_WRITE, 0, api.NULL, api.OPEN_EXISTING, 0, api.NULL
        )
        api.SetNamedPipeHandleState(writer.fileno(), _PIPE_NOWAIT, None, None)
        try:
            api.ConnectNamedPipe(reader.fileno(), False)
        except OSError as exc:
            # CreateFile can connect before the server observes the connection.
            if exc.winerror != api.ERROR_PIPE_CONNECTED:
                raise
        on_error.pop_all()
    return reader, writer


def _channel(ctx):
    if _winapi is not None:
        return _windows_channel()
    reader, writer = ctx.Pipe(duplex=False)
    with ExitStack() as on_error:
        on_error.callback(reader.close)
        on_error.callback(writer.close)
        os.set_blocking(reader.fileno(), False)
        os.set_blocking(writer.fileno(), False)
        on_error.pop_all()
    return reader, writer


def _read(reader, size):
    if _winapi is None:
        try:
            return os.read(reader.fileno(), size)
        except BlockingIOError:
            return None
    try:
        data, status = _winapi.ReadFile(reader.fileno(), size, False)
    except OSError as exc:
        if exc.winerror == _winapi.ERROR_NO_DATA:
            return None
        if exc.winerror == _winapi.ERROR_BROKEN_PIPE:
            return b""
        raise
    # A successful zero-byte Windows read does not prove that the writer closed.
    _require(status == 0 and data)
    return data


def _write(writer, data):
    if _winapi is None:
        written = os.write(writer.fileno(), data)
    else:
        written, status = _winapi.WriteFile(writer.fileno(), data, False)
        _require(status == 0)
    _require(written == len(data))


def _send_frame(writer, packet):
    _write(writer, _HEADER.pack(len(packet)) + packet)


def _read_ack(permit, deadline):
    received, eof = _fill(permit, len(_ACK) + 1, deadline)
    _require(received == _ACK and eof)


def _fill(reader, count, deadline):
    data = bytearray()
    while len(data) < count:
        if time.monotonic() >= deadline:
            return bytes(data), False
        chunk = _read(reader, count - len(data))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return bytes(data), False
        if chunk is None:
            time.sleep(min(_POLL_SECONDS, remaining))
        elif not chunk:
            return bytes(data), True
        else:
            data.extend(chunk)
    return bytes(data), False


def _frame(reader, deadline):
    header, eof = _fill(reader, _HEADER.size, deadline)
    if not header:
        return None, "EOF" if eof else "TIMEOUT"
    if len(header) != _HEADER.size:
        return None, "HEADER"
    (size,) = _HEADER.unpack(header)
    if size > _WITNESS_SIZE + 1:
        return None, "OVERSIZE"
    data, _ = _fill(reader, size, deadline)
    if len(data) != size:
        return None, "BODY"
    return data, None


def _receive(reader, action, witness, deadline, acknowledge=None):
    try:
        packet, error = _frame(reader, deadline)
        if error:
            return "MISSING" if error == "EOF" else error
        if len(packet) != _WITNESS_SIZE:
            return "LENGTH"
        if action == "write":
            witness[0] = packet
            try:
                acknowledge()
            except BaseException:
                return "ACK"
        elif not hmac.compare_digest(packet, witness[0]):
            return "WITNESS"
        extra, error = _frame(reader, deadline)
        if error == "EOF":
            return None
        if error == "TIMEOUT":
            return "NO_EOF"
        if error:
            return error
        return "EXTRA" if extra else "EXTRA_EMPTY"
    except BaseException:
        return "READ"


def _attempt(operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except BaseException:
        return False
    return True


def _exitcode(proc):
    try:
        value = proc.exitcode
        return value if type(value) is int else None
    except BaseException:
        return None


def _finish(proc, deadline, job=None):
    def observe():
        value = _exitcode(proc)
        if value is not None and job is not None:
            job.exit_status = value
        return value

    operations_ok = _attempt(proc.join, max(0, deadline - time.monotonic()))
    initial_status = observe()
    reaped = initial_status is not None
    if not reaped:
        operations_ok &= _attempt(proc.terminate)
        operations_ok &= _attempt(proc.join, _REAP_SECONDS)
        reaped = observe() is not None
    if not reaped:
        operations_ok &= _attempt(proc.kill)
        operations_ok &= _attempt(proc.join, _REAP_SECONDS)
        reaped = observe() is not None
    closed = reaped and _attempt(proc.close)
    return initial_status, operations_ok, reaped, closed


@dataclass
class _RunState:
    jobs: list[_Job] = field(default_factory=list)
    interrupted: bool = False

    @property
    def unreaped(self):
        return any(job.start_attempted and job.exit_status is None for job in self.jobs)

    @property
    def cleanup_safe(self):
        return not any(
            (job.may_write or job.may_delete) and job.exit_status is None for job in self.jobs
        )


class _UnreapedWorker(ValueError):
    """The probe cannot enter multiprocessing's implicit unbounded exit join."""


@dataclass
class _Job:
    proc: object = None
    started: bool = False
    start_attempted: bool = False
    may_write: bool = False
    may_delete: bool = False
    grant_reader: object = None
    grant_writer: object = None
    exit_status: int | None = None
    reader: object = None
    writer: object = None
    permit_reader: object = None
    permit_writer: object = None
    failures: list[str] = field(default_factory=list)

    def close(self, endpoint):
        connection = getattr(self, endpoint)
        setattr(self, endpoint, None)
        if connection is not None and not _attempt(connection.close):
            self.failures.append("CLOSE")
            # POSIX Connection.close is idempotent. A Windows raw handle can
            # be reused after a successful but interrupted CloseHandle; never
            # retry its numeric value when the outcome is ambiguous.
            if not isinstance(connection, _WindowsEndpoint):
                _attempt(connection.close)


def _approve(job, write_state, deadline):
    _require(not job.failures and not write_state.interrupted and time.monotonic() < deadline)
    job.may_write = True
    try:
        _write(job.permit_writer, _ACK)
    finally:
        # The worker must observe EOF before it may mutate. Closing here avoids
        # a circular wait with the worker's ACK validation.
        job.close("permit_writer")


def _grant_worker(job, state, action, deadline):
    _require(job.started and job.proc.pid is not None and not job.failures)
    recovery = False
    if action == "cleanup":
        _require(state.cleanup_safe)
        # A previous write ACK may have been delivered. Its writer has
        # exited, so the ownership-checked cleanup may proceed on interrupt.
        recovery = any(previous.may_write for previous in state.jobs if previous is not job)
        job.may_delete = True
    _require(time.monotonic() < deadline and (recovery or not state.interrupted))
    # One nonblocking write. Even on ambiguous delivery, never retransmit.
    _write(job.grant_writer, _START_GRANT)


def _start(job, ctx, service, action, witness, deadline, state):
    try:
        job.reader, job.writer = _channel(ctx)
        if action == "write":
            job.permit_reader, job.permit_writer = _channel(ctx)
        job.grant_reader, job.grant_writer = _channel(ctx)
        inherited = ()
        if ctx.get_start_method() == "fork":
            inherited = tuple(
                end for end in (job.grant_writer, job.permit_writer, job.reader) if end is not None
            )
        worker_args = (
            service,
            action,
            witness[0],
            job.writer,
            witness[1],
            job.permit_reader,
            deadline,
        )
        job.proc = ctx.Process(
            target=_gated_worker,
            args=(_worker, job.grant_reader, inherited, worker_args, deadline),
        )
        _require(time.monotonic() < deadline)
        job.start_attempted = True
        job.proc.start()
        job.started = True
        for endpoint in ("writer", "permit_reader", "grant_reader"):
            job.close(endpoint)
        _grant_worker(job, state, action, deadline)
    except (KeyboardInterrupt, SystemExit):
        state.interrupted = True
        job.failures.append("START")
    except BaseException:
        job.failures.append("START")
    finally:
        # Closing the single sender releases EOF without waiting for the
        # receiver. On an unsuccessful start the stream carries no grant.
        for endpoint in ("grant_writer", "grant_reader", "writer", "permit_reader"):
            try:
                job.close(endpoint)
            except BaseException:
                job.failures.append("CLOSE")


def _settle(job, deadline):
    if job.proc is None:
        return None, False
    if not job.start_attempted:
        if not _attempt(job.proc.close):
            job.failures.append("CLOSE")
        return None, False
    status, operations_ok, reaped, closed = _finish(job.proc, deadline, job)
    if not operations_ok or not reaped:
        job.failures.append("REAP")
    if not reaped:
        job.failures.append("UNRESOLVED")
    if reaped and not closed:
        job.failures.append("CLOSE")
    return status, reaped


def _batch(ctx, service, action, witness, count=1, *, state=None):
    _require(action in ("empty", "write", "read", "restart", "cleanup"))
    if action == "write":
        _require(count == 1 and state is not None)
    state = state if state is not None else _RunState()
    print("VAULT_BEGIN", action, flush=True)
    jobs = []
    deadline = time.monotonic() + _BATCH_SECONDS
    completed_ipc = False
    try:
        for _ in range(count):
            job = _Job()
            jobs.append(job)
            state.jobs.append(job)
            _start(job, ctx, service, action, witness, deadline, state)
            if not job.started:
                break
        for job in jobs:
            if job.started:
                # Closures and process failures still deny qualification, but cannot undo a deposit.
                failure = _receive(
                    job.reader,
                    action,
                    witness,
                    deadline,
                    lambda: _approve(job, state, deadline),
                )
                if failure:
                    job.failures.append(failure)
        completed_ipc = True
    finally:
        # Every operation is isolated so an interruption cannot skip another
        # worker. Exit status is recorded inside _finish as soon as observed.
        for job in jobs:
            for endpoint in ("permit_writer", "reader"):
                try:
                    job.close(endpoint)
                except BaseException:
                    job.failures.append("CLOSE")
        outcomes = []
        for job in jobs:
            try:
                outcome = _settle(
                    job, deadline if completed_ipc and job.started else time.monotonic()
                )
            except BaseException:
                job.failures.append("REAP")
                try:
                    outcome = _settle(job, time.monotonic())
                except BaseException:
                    outcome = (job.exit_status, job.exit_status is not None)
            if job.start_attempted and job.exit_status is None and "UNRESOLVED" not in job.failures:
                job.failures.append("UNRESOLVED")
            outcomes.append(outcome)
        for status, _ in outcomes:
            label = "TIMEOUT" if status is None else "ZERO" if status == 0 else "NONZERO"
            if not _attempt(print, "VAULT_EXIT", action, label, flush=True):
                state.interrupted = True
        for job, (status, reaped) in zip(jobs, outcomes, strict=True):
            if reaped:
                if not _attempt(print, "VAULT_REAPED", action, flush=True):
                    state.interrupted = True
            for code in job.failures:
                if not _attempt(print, "VAULT_IPC_FAIL", action, code, flush=True):
                    state.interrupted = True
            if completed_ipc and job.started and status == 0 and reaped and not job.failures:
                if not _attempt(print, "VAULT_IPC_COMPLETE", action, flush=True):
                    state.interrupted = True
    _require(
        len(jobs) == count
        and not state.interrupted
        and all(
            job.started and status == 0 and reaped and not job.failures
            for job, (status, reaped) in zip(jobs, outcomes, strict=True)
        )
    )
    print("VAULT_COMPLETE", action, flush=True)


def _vault() -> None:
    _authorize()
    ctx = multiprocessing.get_context("spawn")
    service = "CryptoHunter-CI-" + secrets.token_hex(16)
    # Unique, independent MAC key for this spawn group. No value or MAC
    # crosses the log boundary. A valid packet alone never proves success.
    witness = [secrets.token_bytes(32), secrets.token_bytes(32)]
    state = _RunState()
    with _defer_interrupts(state):
        try:
            _batch(ctx, service, "empty", witness, state=state)
            try:
                _batch(ctx, service, "write", witness, state=state)
                _batch(ctx, service, "read", witness, 2, state=state)
                _batch(ctx, service, "restart", witness, state=state)
            finally:
                if state.cleanup_safe:
                    _batch(ctx, service, "cleanup", witness, state=state)
                else:
                    _attempt(print, "VAULT_IPC_FAIL cleanup UNRESOLVED", flush=True)
                    _require(False)
        finally:
            if state.unreaped:
                raise _UnreapedWorker("Incomplete probe evidence") from None
            _require(not state.interrupted)
    _require(not state.interrupted)


@contextmanager
def _defer_interrupts(state):
    previous = {}

    def defer(signum, frame):
        state.interrupted = True

    try:
        for signum in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
            if signum is not None:
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, defer)
        yield
    finally:
        for signum, handler in previous.items():
            if not _attempt(signal.signal, signum, handler):
                state.interrupted = True
