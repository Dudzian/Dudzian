"""Bounded worker entry on local nonblocking pipes. No credential backend."""

import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from tests.update import winvault_probe as probe

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux process integration")


def _marker(path):
    Path(path).touch()


@pytest.mark.parametrize("method", ["spawn", "fork"])
@pytest.mark.parametrize(
    ("message", "keep_writer", "entered"),
    [
        (b"GO", False, True),
        (b"G", False, False),
        (b"", False, False),
        (b"NO", False, False),
        (b"GOGO", False, False),
        (b"GO", True, False),
    ],
)
def test_grant_requires_one_message_and_eof(method, message, keep_writer, entered, tmp_path):
    ctx = mp.get_context(method)
    reader, writer = probe._channel(ctx)
    marker = tmp_path / "entry"
    deadline = time.monotonic() + (1.5 if keep_writer else 5)
    proc = ctx.Process(
        target=probe._gated_worker,
        args=(
            _marker,
            reader,
            (writer,) if method == "fork" else (),
            (marker,),
            deadline,
        ),
    )
    try:
        proc.start()
        reader.close()
        if message:
            probe._write(writer, message)
        if not keep_writer:
            writer.close()
        proc.join(6)
        assert proc.exitcode == (0 if entered else 1)
        assert marker.exists() == entered
    finally:
        reader.close()
        writer.close()
        probe._finish(proc, time.monotonic())


def _dying_gate(target, reader, inherited, worker_args, deadline):
    # Under spawn a fresh interpreter imports the original module. Under
    # fork the test interposes only on Process construction in the parent.
    original = probe._gated_worker

    def observe(endpoint, size):
        try:
            os.read(endpoint.fileno(), size)
        except BlockingIOError:
            os._exit(9)
        raise AssertionError("expected open, empty grant channel")

    probe._read = observe
    original(target, reader, inherited, worker_args, deadline)


def _report(service, action, expected, conn, key, permit, deadline):
    Path(service, action).touch()
    probe._send_frame(conn, expected)
    conn.close()


@pytest.mark.parametrize("method", ["spawn", "fork"])
def test_dead_waiter_does_not_hold_sender_sibling_or_cleanup(method, tmp_path, monkeypatch):
    ctx = mp.get_context(method)
    process = ctx.Process
    state = probe._RunState()
    witness = [bytes(32), bytes(32)]
    monkeypatch.setattr(probe, "_worker", _report)

    def create(**kwargs):
        if len(state.jobs) == 1:
            kwargs["target"] = _dying_gate
        return process(**kwargs)

    monkeypatch.setattr(ctx, "Process", create)
    grant = probe._grant_worker
    refused = []

    def after_exit(job, *args):
        if len(state.jobs) == 1:
            job.proc.join(5)
            assert job.proc.exitcode == 9
            start = time.monotonic()
            with pytest.raises(BrokenPipeError):
                grant(job, *args)
            refused.append(time.monotonic() - start)
            raise BrokenPipeError
        grant(job, *args)

    monkeypatch.setattr(probe, "_grant_worker", after_exit)
    with pytest.raises(ValueError):
        probe._batch(ctx, str(tmp_path), "read", witness, 2, state=state)
    assert len(refused) == 1 and refused[0] < 1
    assert [job.exit_status for job in state.jobs] == [9, 0]
    assert "START" in state.jobs[0].failures and not state.jobs[1].failures
    assert (tmp_path / "read").exists() and state.cleanup_safe
    probe._batch(ctx, str(tmp_path), "cleanup", witness, state=state)
    assert (tmp_path / "cleanup").exists() and not state.unreaped


@pytest.mark.parametrize(
    ("prior_write", "exit_status", "allowed"),
    [
        (False, 0, False),
        (True, None, False),
        (True, 1, True),
    ],
)
def test_interrupted_cleanup_requires_settled_possible_write(
    prior_write, exit_status, allowed, tmp_path, monkeypatch
):
    state = probe._RunState(
        jobs=[probe._Job(start_attempted=True, may_write=prior_write, exit_status=exit_status)],
        interrupted=True,
    )
    monkeypatch.setattr(probe, "_worker", _report)
    with pytest.raises(ValueError):
        probe._batch(
            mp.get_context("spawn"), str(tmp_path), "cleanup", [bytes(32), bytes(32)], state=state
        )
    assert (tmp_path / "cleanup").exists() == allowed
    assert state.jobs[-1].exit_status == (0 if allowed else 1)
