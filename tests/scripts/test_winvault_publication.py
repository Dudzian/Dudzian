"""Portable controls for the publication delta. No credential backend or Windows result."""

import multiprocessing
from pathlib import Path
import signal
import subprocess
from unittest.mock import Mock, patch

import pytest

from tests.update import winvault_gate as gate, winvault_qualification as qualification


@pytest.mark.parametrize("case", ["partial", "ambiguous", "start"])
def test_synthetic_delivery(case, tmp_path):
    qualification._delivery(multiprocessing.get_context("spawn"), tmp_path, case)


def test_synthetic_worker_sequence(tmp_path):
    qualification._sequence(multiprocessing.get_context("spawn"), tmp_path, signal.SIGINT)


def test_synthetic_transport_and_redaction():
    qualification._transport(multiprocessing.get_context("spawn"))
    qualification._redaction()


@pytest.mark.parametrize(
    "stdout,stderr,code,passed",
    [
        (b"WINVAULT SYNTHETIC PASSED\r\n", b"", 0, True),
        (b"", b"", 0, False),
        (b"WINVAULT SYNTHETIC PASSED\nprivate", b"", 0, False),
        (b"WINVAULT SYNTHETIC PASSED\n", b"private", 0, False),
        (b"WINVAULT SYNTHETIC PASSED\n", b"", 1, False),
    ],
)
def test_synthetic_result_controls_vault_start(
    tmp_path, monkeypatch, capsys, stdout, stderr, code, passed
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path))
    lock = Path("source/tests/update/winvault.lock")
    lock.parent.mkdir(parents=True)
    lock.touch()
    native = subprocess.CompletedProcess(
        [], 0, "\n".join(gate.expected_lines("winvault")).encode(), b""
    )
    child = Mock(side_effect=[subprocess.CompletedProcess([], code, stdout, stderr), native])
    with (
        patch.object(gate, "runtime", return_value="token"),
        patch.object(gate, "install"),
        patch.object(gate, "_bounded_child", child),
    ):
        if passed:
            gate.run("winvault")
        else:
            with pytest.raises(RuntimeError):
                gate.run("winvault")
    modes = [call.args[0][-1] for call in child.call_args_list]
    assert modes == (["qualify", "child"] if passed else ["qualify"])
    assert "private" not in capsys.readouterr().out


@pytest.mark.parametrize("unexpected", ["CLOSE", "REAP", "UNRESOLVED"])
def test_synthetic_expected_refusal_rejects_an_extra_failure(tmp_path, unexpected):
    probe = qualification.probe
    settle = probe._settle

    def add_failure(job, deadline):
        outcome = settle(job, deadline)
        job.failures.append(unexpected)
        return outcome

    with patch.object(probe, "_settle", add_failure), pytest.raises(RuntimeError):
        qualification._delivery(multiprocessing.get_context("spawn"), tmp_path, "partial")
