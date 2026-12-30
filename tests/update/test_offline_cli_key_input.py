from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO, TextIOWrapper
from pathlib import Path

import pytest

from core.update.installer import verify_release_archive
from scripts import (
    build_offline_distribution,
    offline_update,
    package_offline_release,
    package_update,
)


@pytest.mark.parametrize(
    ("main", "args"),
    [
        (offline_update.main, ["verify-release", "--archive", "unused"]),
        (offline_update.main, ["install-release", "--archive", "unused", "--signing-key-stdin"]),
        (
            build_offline_distribution.main,
            ["--payload", "x", "--output", "y", "--package-id", "a", "--version", "1"],
        ),
        (package_offline_release.main, ["--version", "1", "--output", "unused"]),
        (package_update.main, ["x", "y", "--package-id", "a", "--version", "1"]),
    ],
)
@pytest.mark.parametrize("inline", [False, True])
def test_legacy_secret_option_is_redacted(main, args, inline, capsys) -> None:
    marker = "synthetic-argv-redaction-marker"
    legacy = [f"--signing-key={marker}"] if inline else ["--signing-key", marker]
    with pytest.raises(SystemExit) as exc:
        main([*args, *legacy])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert marker not in (captured.out + captured.err)


@pytest.mark.parametrize("material", [b"", b" \t\n", b"x" * 4097, b"\xff", b"a\x00b", b"a\nb"])
def test_install_rejects_malformed_stdin(material, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(material)))
    with pytest.raises(SystemExit) as exc:
        offline_update.main(["install-release", "--archive", "unopened", "--signing-key-stdin"])
    assert exc.value.code != 0


def test_package_builder_rejects_ambiguous_sources(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        package_update.main(
            [
                "x",
                "y",
                "--package-id",
                "a",
                "--version",
                "1",
                "--signing-key-file",
                "unused",
                "--signing-key-stdin",
            ]
        )
    assert exc.value.code == 2
    assert "unused" not in capsys.readouterr().err


def test_distribution_cli_reads_stdin_at_real_entry_point(tmp_path: Path) -> None:
    source = tmp_path / "contents"
    source.mkdir()
    (source / "model").write_bytes(b"MODEL")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_offline_distribution",
            "--payload",
            str(source),
            "--output",
            str(tmp_path / "release.dudzianpkg"),
            "--package-id",
            "candidate",
            "--version",
            "1",
            "--signing-key-stdin",
            "--signing-key-id",
            "release",
        ],
        input=b"c3ludGhldGljLWtleQ==\n",
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert json.loads(result.stdout)["signature_verified"] is True
    assert b"c3ludGhldGljLWtleQ==" not in result.stdout + result.stderr


def test_release_diagnostic_reports_unverified_authenticity(tmp_path: Path, capsys) -> None:
    archive = tmp_path / "release.tgz"
    offline_update.main(["prepare-release", "--version", "1", "--output", str(archive)])
    assert verify_release_archive(archive)["version"] == "1"
    capsys.readouterr()
    offline_update.main(["verify-release", "--archive", str(archive)])
    assert "Autentyczność niezweryfikowana" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        offline_update.main(["install-release", "--archive", str(archive)])
    assert exc.value.code == 2
