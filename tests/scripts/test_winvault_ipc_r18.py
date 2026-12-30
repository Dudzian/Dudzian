"""R18 regression IDs plus byte-stream and process lifecycle controls for R19."""

import multiprocessing
import os
import subprocess
import time
from unittest.mock import Mock, call

import pytest

from tests.update import winvault_gate as gate, winvault_probe as probe

TOKEN = b"x" * 32


def _send_only(writer, packets, hold):
    for packet in packets:
        probe._send_frame(writer, packet)
    if hold:
        time.sleep(2)
    writer.close()


@pytest.mark.parametrize(
    ("case", "packets", "hold", "exit_code", "stage"),
    [
        ("valid", [TOKEN], False, 0, None),
        ("missing", [], False, 0, "MISSING"),
        ("empty", [b""], False, 0, "LENGTH"),
        ("short", [TOKEN[:-1]], False, 0, "LENGTH"),
        ("long", [TOKEN + b"y"], False, 0, "LENGTH"),
        ("witness", [b"z" * 32], False, 0, "WITNESS"),
        ("extra", [TOKEN, TOKEN], False, 0, "EXTRA"),
        pytest.param(
            "extra_empty",
            [TOKEN, b""],
            False,
            0,
            "EXTRA_EMPTY",
            id="extra_empty-packets7-False-0-EXTRA",
        ),
    ],
)
def test_real_linux_pipe(monkeypatch, capsys, case, packets, hold, exit_code, stage):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("Linux fork test")
    ctx = multiprocessing.get_context("fork")
    monkeypatch.setattr(
        probe,
        "_worker",
        lambda service, action, expected, writer, key, permit, deadline: _send_only(
            writer, packets, hold
        ),
    )
    witness = [TOKEN, bytes(32)]
    if stage is None:
        probe._batch(ctx, "synthetic", "empty", witness)
    else:
        with pytest.raises(ValueError):
            probe._batch(ctx, "synthetic", "empty", witness)
    lines = capsys.readouterr().out.splitlines()
    if stage:
        assert "VAULT_IPC_FAIL empty " + stage in lines
        assert "VAULT_COMPLETE empty" not in lines
    else:
        assert "VAULT_IPC_COMPLETE empty" in lines
        assert lines[-1] == "VAULT_COMPLETE empty"


def test_read_two_processes_and_cleanup(monkeypatch, capsys):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("Linux fork test")
    ctx = multiprocessing.get_context("fork")
    monkeypatch.setattr(
        probe,
        "_worker",
        lambda service, action, expected, writer, key, permit, deadline: _send_only(
            writer, [TOKEN], False
        ),
    )
    probe._batch(ctx, "synthetic", "read", [TOKEN, bytes(32)], 2)
    probe._batch(ctx, "synthetic", "cleanup", [TOKEN, bytes(32)])
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("VAULT_IPC_COMPLETE read") == 2
    assert "VAULT_COMPLETE cleanup" in lines


def test_nonzero_exit_and_close_errors(monkeypatch, capsys):
    ctx = Mock()
    reader = Mock()
    writer = Mock()
    proc = ctx.Process.return_value
    proc.exitcode = 1
    reader.close.side_effect = OSError("private")
    writer.close.side_effect = OSError("private")
    monkeypatch.setattr(probe, "_channel", Mock(side_effect=[(reader, writer), (Mock(), Mock())]))
    monkeypatch.setattr(probe, "_read", Mock(side_effect=[probe._HEADER.pack(32), TOKEN, b""]))
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "empty", [TOKEN, bytes(32)])
    lines = capsys.readouterr().out.splitlines()
    assert "VAULT_EXIT empty NONZERO" in lines
    assert lines.count("VAULT_IPC_FAIL empty CLOSE") == 2
    assert "VAULT_COMPLETE empty" not in lines
    assert "private" not in "\n".join(lines)


def test_unexpected_system_error_is_redacted(monkeypatch, capsys):
    monkeypatch.setattr(probe, "_read", Mock(side_effect=OSError("private")))
    assert probe._receive(Mock(), "empty", [TOKEN], time.monotonic() + 1) == "READ"
    assert "private" not in capsys.readouterr().out


def test_open_writer_and_timeout_fail_closed(monkeypatch):
    clock = Mock(side_effect=[0, 0, 0, 0, 1])
    monkeypatch.setattr(probe.time, "monotonic", clock)
    monkeypatch.setattr(probe, "_read", Mock(side_effect=[probe._HEADER.pack(32), TOKEN]))
    assert probe._receive(Mock(), "empty", [TOKEN], 1) == "NO_EOF"
    assert (
        probe._receive(Mock(), "empty", [TOKEN], 0) == "READ"
    )  # An unexpected clock error denies.
    clock.side_effect = None
    clock.return_value = 1
    assert probe._receive(Mock(), "empty", [TOKEN], 1) == "TIMEOUT"


def test_long_packet_and_read_error(monkeypatch):
    read = Mock(side_effect=[probe._HEADER.pack(33), TOKEN + b"y"])
    monkeypatch.setattr(probe, "_read", read)
    assert probe._receive(Mock(), "empty", [TOKEN], time.monotonic() + 1) == "LENGTH"
    read.side_effect = OSError("private")
    assert probe._receive(Mock(), "empty", [TOKEN], time.monotonic() + 1) == "READ"


def _encoded(data):
    return probe._HEADER.pack(len(data)) + data


def _raw_child(writer, chunks, delay=0, hold=0):
    try:
        for chunk in chunks:
            probe._write(writer, chunk)
            if delay:
                time.sleep(delay)
        if hold:
            time.sleep(hold)
    finally:
        writer.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX nonblocking pipe integration")
@pytest.mark.parametrize(
    ("chunks", "result"),
    [
        ((b"\0\0",), "HEADER"),
        ((probe._HEADER.pack(32),), "BODY"),
        ((probe._HEADER.pack(32), TOKEN[:10]), "BODY"),
        ((_encoded(TOKEN), b"\0"), "HEADER"),
        ((_encoded(TOKEN), probe._HEADER.pack(32)), "BODY"),
        ((_encoded(TOKEN), _encoded(b"")), "EXTRA_EMPTY"),
        ((_encoded(TOKEN), probe._HEADER.pack(65535)), "OVERSIZE"),
        ((probe._HEADER.pack(65535),), "OVERSIZE"),
        ((_encoded(TOKEN)[:2], _encoded(TOKEN)[2:5], _encoded(TOKEN)[5:]), None),
    ],
    ids=[
        "header",
        "no-body",
        "short-body",
        "extra-header",
        "extra-no-body",
        "extra-empty",
        "extra-large",
        "large",
        "fragmented-valid",
    ],
)
def test_spawn_frames(chunks, result):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = probe._channel(ctx)
    proc = ctx.Process(target=_raw_child, args=(writer, chunks, 0.01))
    try:
        proc.start()
        writer.close()
        assert probe._receive(reader, "read", [TOKEN], time.monotonic() + 4) == result
    finally:
        reader.close()
        writer.close()
        assert probe._finish(proc, time.monotonic() + 2) == (0, True, True, True)


@pytest.mark.skipif(os.name != "posix", reason="POSIX deadlines and termination")
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ((), "TIMEOUT"),
        ((b"\0",), "HEADER"),
        ((probe._HEADER.pack(32),), "BODY"),
        ((_encoded(TOKEN),), "NO_EOF"),
    ],
    ids=["absent", "header", "body", "no-eof"],
)
def test_linux_open_peer_uses_one_budget(chunks, expected):
    ctx = multiprocessing.get_context("fork")
    reader, writer = probe._channel(ctx)
    proc = ctx.Process(target=_raw_child, args=(writer, chunks, 0, 10))
    proc.start()
    writer.close()
    try:
        start = time.monotonic()
        assert probe._receive(reader, "read", [TOKEN], start + 0.35) == expected
        assert 0.28 <= time.monotonic() - start < 1.5
    finally:
        reader.close()
        initial, operations_ok, reaped, closed = probe._finish(proc, time.monotonic())
    assert initial is None and operations_ok and reaped and closed
    assert proc not in multiprocessing.active_children()


def _spawn_batch_worker(service, action, expected, conn, key, permit, deadline):
    try:
        if action == "write":
            probe._send_frame(conn, TOKEN)
            data, _ = probe._fill(permit, 1, deadline)
            assert data == probe._ACK
            raise SystemExit(4)
        if action == "cleanup" and expected != TOKEN:
            raise SystemExit(5)
        probe._send_frame(conn, expected)
    finally:
        conn.close()
        if permit is not None:
            permit.close()


@pytest.mark.skipif(os.name != "posix", reason="Linux spawn integration")
@pytest.mark.parametrize("close_fault", [False, True])
def test_spawn_write_deposit_survives_exit_and_reap_close(monkeypatch, capsys, close_fault):
    ctx = multiprocessing.get_context("spawn")
    monkeypatch.setattr(probe, "_worker", _spawn_batch_worker)
    if close_fault:
        attempt = probe._attempt

        def fail_process_close(operation, *args, **kwargs):
            result = attempt(operation, *args, **kwargs)
            if getattr(operation, "__name__", None) == "close" and isinstance(
                getattr(operation, "__self__", None), multiprocessing.process.BaseProcess
            ):
                return False
            return result

        monkeypatch.setattr(probe, "_attempt", fail_process_close)
    witness = [bytes(32), bytes(32)]
    state = probe._RunState()
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "write", witness, state=state)
    assert state.cleanup_safe and witness[0] == TOKEN
    lines = capsys.readouterr().out.splitlines()
    assert "VAULT_EXIT write NONZERO" in lines
    assert "VAULT_COMPLETE write" not in lines
    if close_fault:
        assert "VAULT_IPC_FAIL write CLOSE" in lines
        monkeypatch.setattr(probe, "_attempt", attempt)
    probe._batch(ctx, "synthetic", "cleanup", witness)
    assert "VAULT_COMPLETE cleanup" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="Linux spawn integration")
def test_spawn_two_read_workers(monkeypatch, capsys):
    monkeypatch.setattr(probe, "_worker", _spawn_batch_worker)
    probe._batch(multiprocessing.get_context("spawn"), "synthetic", "read", [TOKEN, bytes(32)], 2)
    assert capsys.readouterr().out.splitlines().count("VAULT_IPC_COMPLETE read") == 2


@pytest.mark.parametrize("failure", ["start", "start-after-pid", "create"])
def test_start_failure_denies_without_ack(monkeypatch, capsys, failure):
    ctx = Mock()
    reader, writer, permit_reader, permit_writer = (Mock() for _ in range(4))
    channels = [(reader, writer), (permit_reader, permit_writer), (Mock(), Mock())]
    factory = Mock(
        side_effect=channels if failure != "create" else [channels[0], OSError("private")]
    )
    monkeypatch.setattr(probe, "_channel", factory)
    proc = ctx.Process.return_value
    proc.pid = 17 if failure == "start-after-pid" else None
    proc.exitcode = 1
    proc.start.side_effect = OSError("private")
    write = Mock()
    monkeypatch.setattr(probe, "_write", write)
    state = probe._RunState()
    original = bytes(32)
    witness = [original, original]
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "write", witness, state=state)
    assert state.cleanup_safe and witness == [original, original]
    write.assert_not_called()
    reader.close.assert_called_once()
    writer.close.assert_called_once()
    if failure != "create":
        permit_reader.close.assert_called_once()
        permit_writer.close.assert_called_once()
        proc.close.assert_called_once()
        # A failed start cannot prove that no worker exists, even with no PID.
        assert proc.join.called
    log = capsys.readouterr().out
    assert "VAULT_IPC_FAIL write START" in log and "private" not in log


@pytest.mark.parametrize(
    "faults",
    [
        (),
        ("join",),
        ("terminate",),
        ("join", "terminate"),
        ("kill",),
        ("close",),
        ("join", "terminate", "kill", "close"),
    ],
)
def test_finish_fallback_attempts(faults):
    proc = Mock()
    for name in faults:
        getattr(proc, name).side_effect = OSError("private")
    reaped = "kill" not in faults
    type(proc).exitcode = property(Mock(side_effect=[None, None, 0 if reaped else None]))
    assert probe._finish(proc, time.monotonic()) == (
        None,
        not (set(faults) - {"close"}),
        reaped,
        reaped and "close" not in faults,
    )
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.join.call_args_list == [
        call(0),
        call(probe._REAP_SECONDS),
        call(probe._REAP_SECONDS),
    ]
    assert proc.close.called == reaped


def test_cancelled_read_reaps_and_closes(monkeypatch):
    ctx = Mock()
    ctx.Process.return_value.exitcode = 0
    reader, writer = Mock(), Mock()
    monkeypatch.setattr(probe, "_channel", Mock(side_effect=[(reader, writer), (Mock(), Mock())]))
    monkeypatch.setattr(probe, "_write", Mock())
    monkeypatch.setattr(probe, "_read", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(ValueError):
        probe._batch(ctx, "synthetic", "empty", [TOKEN, bytes(32)])
    reader.close.assert_called_once()
    writer.close.assert_called_once()
    ctx.Process.return_value.close.assert_called_once()


def test_unresolved_writer_does_not_run_cleanup(monkeypatch, capsys):
    def batch(ctx, service, action, witness, *, state=None):
        if action == "write":
            state.jobs.append(probe._Job(start_attempted=True, may_write=True))
            raise ValueError("synthetic")
        assert action == "empty"

    monkeypatch.setattr(probe, "_authorize", Mock())
    monkeypatch.setattr(probe, "_batch", batch)
    with pytest.raises(probe._UnreapedWorker, match="Incomplete probe evidence"):
        probe._vault()
    assert capsys.readouterr().out.splitlines() == ["VAULT_IPC_FAIL cleanup UNRESOLVED"]


@pytest.mark.parametrize(
    "owner,correct,deleted",
    [("owner", True, True), ("other", True, False), ("owner", False, False)],
)
def test_cleanup_preserves_ownership_checks(monkeypatch, owner, correct, deleted):
    monkeypatch.setattr(probe, "_authorize", Mock())
    native = Mock()
    record = type("Record", (dict,), {})({"UserName": owner})
    record.value = "0" * 64
    key = bytes(32)
    witness = probe._witness(record.value, key) if correct else TOKEN
    native._read_credential.side_effect = (record, None, None, None)
    if deleted:
        probe._owned_cleanup(native, "synthetic", witness, key)
        assert native._read_credential.call_args_list == [
            call("synthetic"),
            call("synthetic"),
            call("owner@synthetic"),
            call("other@synthetic"),
        ]
    else:
        with pytest.raises(ValueError):
            probe._owned_cleanup(native, "synthetic", witness, key)
    assert native._delete_password.called == deleted


@pytest.mark.parametrize("job", gate.JOBS)
def test_gate_allows_only_fixed_diagnostics(job, capsys):
    codes = "TIMEOUT MISSING HEADER BODY LENGTH OVERSIZE WITNESS EXTRA EXTRA_EMPTY NO_EOF READ ACK START CLOSE REAP UNRESOLVED".split()
    allowed = [
        f"VAULT_IPC_FAIL {phase} {code}"
        for phase in ("empty", "write", "read", "restart", "cleanup")
        for code in codes
    ]
    allowed += ["VAULT_WORKER DEPOSIT_ACK", "VAULT_WORKER CLOSE"]
    expected = gate.expected_lines(job)
    unknown = [
        "VAULT_IPC_FAIL read private",
        "VAULT_IPC_FAIL private READ",
        "VAULT_WORKER private",
        "VAULT_IPC_FAIL read BODY private",
    ]
    for marker in allowed + unknown:
        for lines in ([marker], [*expected, marker]):
            result = subprocess.CompletedProcess([], 0, "\n".join(lines).encode(), b"")
            with pytest.raises(RuntimeError):
                gate.evidence(job, result)
            output = capsys.readouterr().out.splitlines()
            assert (marker in output) == (marker in allowed)


def test_isolated_gate_exits_without_implicit_join_on_unreaped_worker(monkeypatch):
    import atexit
    import multiprocessing.util

    unregister = Mock()
    monkeypatch.setattr(atexit, "unregister", unregister)
    monkeypatch.setattr(multiprocessing.util, "_exiting", False)
    monkeypatch.setattr(gate, "authorize", Mock())
    monkeypatch.setattr(gate, "require_no_ml", Mock())
    monkeypatch.setattr(gate.sys, "path", list(gate.sys.path))
    monkeypatch.setattr(probe, "_vault", Mock(side_effect=probe._UnreapedWorker))
    fatal_exit = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(gate.os, "_exit", fatal_exit)
    with pytest.raises(SystemExit) as caught:
        gate.child_main("winvault")
    assert caught.value.code == 1
    assert fatal_exit.call_args_list == [call(1), call(1)]
    unregister.assert_called_once_with(multiprocessing.util._exit_function)
    assert multiprocessing.util._exiting is True


@pytest.mark.parametrize("after", ["ack", "header", "body", "no-eof"])
def test_write_retains_witness_on_late_transport_failure(monkeypatch, after):
    tail = {
        "ack": [],
        "header": [b"\0", b""],
        "body": [probe._HEADER.pack(5), b""],
        "no-eof": [None],
    }
    expected = {"ack": "ACK", "header": "HEADER", "body": "BODY", "no-eof": "NO_EOF"}
    read = Mock(side_effect=[probe._HEADER.pack(32), TOKEN, *tail[after]])
    monkeypatch.setattr(probe, "_read", read)
    clock = Mock(side_effect=[0, 0, 0, 0, 0, 0, 1]) if after == "no-eof" else Mock(return_value=0)
    monkeypatch.setattr(probe.time, "monotonic", clock)
    monkeypatch.setattr(probe.time, "sleep", Mock())
    ack = Mock(side_effect=OSError("private") if after == "ack" else None)
    witness = [bytes(32)]
    assert probe._receive(Mock(), "write", witness, 1, ack) == expected[after]
    assert witness[0] == TOKEN
    ack.assert_called_once()


def test_parent_never_permits_write_after_known_close_failure(monkeypatch):
    writer = Mock()
    job = probe._Job(permit_writer=writer, failures=["CLOSE"])
    state = probe._RunState()
    send = Mock()
    monkeypatch.setattr(probe, "_write", send)
    with pytest.raises(ValueError):
        probe._approve(job, state, time.monotonic() + 1)
    send.assert_not_called()
    assert state.cleanup_safe


@pytest.mark.parametrize("mode", ["denied", "acknowledged", "backend-failure"])
def test_worker_requires_ack_before_mutating_and_redacts_backend(monkeypatch, capsys, mode):
    from bot_core.security import license_keyring

    synthetic_value = "0" * 64
    keyring = Mock()
    native = Mock()
    native._read_credential.return_value = None
    windows = Mock(WinVaultKeyring=Mock(return_value=native))
    disabled = Mock()
    libraries = {
        "keyring": keyring,
        "keyring.backends.Windows": windows,
        "keyring.backends.fail": disabled,
    }
    monkeypatch.setattr(probe, "_authorize", Mock())
    monkeypatch.setattr(probe.importlib, "import_module", libraries.__getitem__)
    monkeypatch.setattr(probe.secrets, "token_hex", lambda length: synthetic_value)
    monkeypatch.setattr(
        license_keyring,
        "read_existing_password",
        Mock(side_effect=(None, synthetic_value, None, None)),
    )
    if mode == "backend-failure":
        native.set_password.side_effect = OSError("private-backend-value")
    channel, permit = Mock(), Mock()
    send = Mock()
    monkeypatch.setattr(probe, "_send_frame", send)
    monkeypatch.setattr(
        probe, "_fill", Mock(return_value=(b"" if mode == "denied" else probe._ACK, True))
    )
    if mode == "acknowledged":
        probe._worker("synthetic", "write", b"", channel, bytes(32), permit, 1)
    else:
        with pytest.raises(SystemExit) as caught:
            probe._worker("synthetic", "write", b"", channel, bytes(32), permit, 1)
        assert caught.value.code == 1
    send.assert_called_once()
    assert native.set_password.called == (mode != "denied")
    channel.close.assert_called_once()
    permit.close.assert_called_once()
    output = capsys.readouterr().out
    assert synthetic_value not in output and "private-backend-value" not in output
    if mode != "acknowledged":
        assert output.splitlines() == [
            "VAULT_WORKER " + ("DEPOSIT_ACK" if mode == "denied" else "CREATE")
        ]
