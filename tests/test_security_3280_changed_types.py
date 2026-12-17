"""Regression tests for explicit mypy coverage of paired sources and type stubs."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.quality import check_security_3280_changed_types


@pytest.mark.parametrize("paired_exit", [0, 1])
def test_type_gate_checks_stub_and_runtime_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paired_exit: int
) -> None:
    (tmp_path / "sample.py").touch()
    (tmp_path / "sample.pyi").touch()
    (tmp_path / "consumer.py").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_changed_types", "a" * 40])
    monkeypatch.setattr(
        check_security_3280_changed_types,
        "changed_python_modules",
        lambda _base: ["./sample.py", "./sample.pyi", "./consumer.py"],
    )

    inventory = {name: b"blob" for name in ("./sample.py", "./sample.pyi", "./consumer.py")}
    monkeypatch.setattr(
        check_security_3280_changed_types,
        "tree_modules",
        lambda ref: inventory if ref == "HEAD" else {},
    )
    commands: list[list[str]] = []

    def run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert not check
        commands.append(command)
        exit_code = paired_exit if command[-1] == "./sample.py" else 0
        return subprocess.CompletedProcess(command, exit_code)

    monkeypatch.setattr(subprocess, "run", run)
    assert check_security_3280_changed_types.main() == paired_exit
    for platform in ("linux", "win32"):
        base_command = [sys.executable, "-m", "mypy", "--platform", platform]
        assert base_command in commands
        assert [*base_command, "./consumer.py", "./sample.pyi"] in commands
        assert [*base_command, "./sample.py"] in commands
    assert len(commands) == 6

    for omitted in inventory:
        monkeypatch.setattr(
            check_security_3280_changed_types,
            "changed_python_modules",
            lambda _base: sorted(set(inventory) - {omitted}),
        )
        with pytest.raises(ValueError, match="Incomplete mypy inventory"):
            check_security_3280_changed_types.main()
    assert len(commands) == 6
