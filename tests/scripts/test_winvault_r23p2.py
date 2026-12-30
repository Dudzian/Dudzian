"""Private publication delta. No real vault, Windows result or network."""

from contextlib import redirect_stdout
import io
import multiprocessing
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from tests.update import winvault_gate as gate, winvault_qualification as q


def test_pending_writer_prevents_go_then_reaps_and_cleans(tmp_path):
    p = q.probe
    grant = p._grant_worker
    seen = []

    def observe(job, state, action, deadline):
        if action == "cleanup":
            writer = state.jobs[0]
            seen.append((writer.may_write, writer.exit_status, state.cleanup_safe))
        return grant(job, state, action, deadline)

    with patch.object(p, "_grant_worker", observe):
        assert (
            q._unsettled(multiprocessing.get_context("spawn"), tmp_path) == "unsettled-then-clean"
        )
    assert seen == [(True, None, False), (True, 0, True)]
    assert not (tmp_path / "owned").exists()


@pytest.mark.parametrize("failure", ["REAP", "CLOSE", "UNRESOLVED"])
def test_failed_settlement_never_enters_recovery(tmp_path, failure):
    p = q.probe
    settle = p._settle

    def reported_error(job, deadline):
        result = settle(job, deadline)
        if job.may_write:
            job.failures.append(failure)
        return result

    with patch.object(p, "_settle", reported_error), pytest.raises(RuntimeError):
        q._unsettled(multiprocessing.get_context("spawn"), tmp_path)
    assert (tmp_path / "owned").is_file()
    assert not (tmp_path / "cleanup.entered").exists()


@pytest.mark.parametrize("fault", ["normal", "retry", "false-closed", "close-error"])
def test_close_result_model(fault):
    p = q.probe
    calls = []

    def close(handle):
        calls.append(handle)
        if handle == 12 and fault == "close-error":
            raise OSError

    reader, writer = p._WindowsEndpoint(11), p._WindowsEndpoint(12)
    original = writer.close

    def changed():
        try:
            original()
        except OSError:
            if fault == "false-closed":
                writer._state = writer.CLOSED
            if fault == "retry":
                p._winapi.CloseHandle(12)
            raise

    with (
        patch.object(p, "_channel", return_value=(reader, writer)),
        patch.object(p, "_winapi", SimpleNamespace(CloseHandle=close)),
        patch.object(p, "_read", return_value=b""),
        patch.object(writer, "close", changed),
    ):
        if fault == "normal":
            assert q._ambiguous_close(None) == "ambiguous-close"
            assert writer._state == writer.AMBIGUOUS
        else:
            with pytest.raises(RuntimeError):
                q._ambiguous_close(None)
    assert calls == [12, 11] and reader._state == reader.CLOSED


CHECKS = (
    (b"GO", False, True),
    (b"G", False, False),
    (b"GOGO", False, False),
    (b"", False, False),
    (b"GO", True, False),
    "nowait",
    "duplicate",
    "redaction",
    "ambiguous-close",
    "SIGINT",
    "SIGBREAK",
    "partial",
    "ambiguous",
    "start",
    "unsettled-then-clean",
)


@pytest.mark.parametrize("index", range(len(CHECKS)))
@pytest.mark.parametrize("fault", ["omitted", "failed"])
def test_every_missing_or_failed_result_denies_child(tmp_path, monkeypatch, index, fault):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    lock = Path("source/tests/update/winvault.lock")
    lock.parent.mkdir(parents=True)
    lock.touch()
    results = list(CHECKS)
    if fault == "omitted":
        results.pop(index)
    else:
        results[index] = None
    modes = []

    def run_child(argv, **kwargs):
        modes.append(argv[-1])
        buf = io.StringIO()
        with redirect_stdout(buf), pytest.raises(RuntimeError):
            gate._report_qualification(tuple(results))
        assert not buf.getvalue()
        # Even a zero exit must not let an absent marker through.
        return subprocess.CompletedProcess(argv, 0, buf.getvalue().encode(), b"")

    with (
        patch.object(gate, "runtime", return_value="fixture"),
        patch.object(gate, "install"),
        patch.object(gate, "_bounded_child", run_child),
        pytest.raises(RuntimeError),
    ):
        gate.run("winvault")
    assert modes == ["qualify"]


def test_qualification_dispatch_and_marker(monkeypatch, capsys):
    monkeypatch.setattr(q, "authorize", lambda job: gate.require(job == "winvault"))
    monkeypatch.setattr(q, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(q.probe, "_winapi", object())
    monkeypatch.setattr(q, "signal", SimpleNamespace(SIGINT="SIGINT", SIGBREAK="SIGBREAK"))
    monkeypatch.setattr(q, "_transport", lambda ctx: CHECKS[:5])
    monkeypatch.setattr(q, "_native_pipe", lambda ctx: CHECKS[5:7])
    monkeypatch.setattr(q, "_redaction", lambda: "redaction")
    monkeypatch.setattr(q, "_ambiguous_close", lambda ctx: "ambiguous-close")
    monkeypatch.setattr(q, "_sequence", lambda ctx, root, sig: sig)
    monkeypatch.setattr(q, "_delivery", lambda ctx, root, case: case)
    monkeypatch.setattr(q, "_unsettled", lambda ctx, root: "unsettled-then-clean")
    results = q.qualify()
    assert results == CHECKS
    gate._report_qualification(results)
    assert capsys.readouterr().out == "WINVAULT SYNTHETIC PASSED\n"
    for name in ("_unsettled", "_ambiguous_close"):
        with patch.object(q, name, side_effect=RuntimeError), pytest.raises(RuntimeError):
            gate._report_qualification(q.qualify())
        assert not capsys.readouterr().out


def test_explicit_refusal_independent_of_action_and_profile():
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
    doc = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert {"pull_request", "workflow_dispatch", "push"} <= doc["on"].keys()
    assert "types" not in doc["on"]["pull_request"]
    job = doc["jobs"]["security-3280-unqualified"]
    assert job["if"].split(" || ") == [
        "github.ref == 'refs/heads/security-3280-final-integration'",
        "github.event.number == 3306",
        "github.head_ref == 'security-3280-final-integration'",
        "github.ref == 'refs/pull/3306/merge'",
    ]
    assert job["permissions"] == {} and "needs" not in job and "continue-on-error" not in job
    (step,) = job["steps"]
    assert step["run"] == "exit 1" and "if" not in step and "continue-on-error" not in step


def test_unrelated_cleanup_start_failure_is_not_evidence(tmp_path):
    p = q.probe
    grant = p._grant_worker

    def fail(job, state, action, deadline):
        if action == "cleanup":
            raise OSError
        return grant(job, state, action, deadline)

    with patch.object(p, "_grant_worker", fail), pytest.raises(RuntimeError):
        q._unsettled(multiprocessing.get_context("spawn"), tmp_path)
    assert (tmp_path / "owned").is_file()
    assert not (tmp_path / "cleanup.entered").exists()
