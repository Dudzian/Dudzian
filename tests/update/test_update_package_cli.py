from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.update.trusted_key import TrustedUpdateKeyError, read_trusted_hmac_key
from scripts import update_package
from tests.update.protected_fixture import write_test_key


def _write_file(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_build_and_verify_package(tmp_path: Path) -> None:
    payload_path = _write_file(tmp_path / "payload.tar", "payload-data")
    diff_path = _write_file(tmp_path / "payload.diff", "diff-data")
    integrity_path = _write_file(tmp_path / "integrity.json", json.dumps({"files": []}))

    output_dir = tmp_path / "package"
    key_file = write_test_key(tmp_path / "key", b"utf8:synthetic-producer-key")

    _check_key_read(key_file)
    _run_build(output_dir, key_file, payload_path, diff_path, integrity_path)
    _check_signed_package(output_dir, key_file)


def _check_key_read(key_file: Path) -> None:
    assert read_trusted_hmac_key(key_file) == b"synthetic-producer-key"


def _invoke_cli(args: list[str], *, invalid_key: bool = False) -> int:
    # main translates exceptions to exit codes. Preserve key failures separately
    # without logging the key, exception text or path.
    failures = []

    def observed(path: Path) -> bytes:
        try:
            value = read_trusted_hmac_key(path)
            assert isinstance(value, bytes)
            return value
        except Exception as error:
            failures.append(error)
            raise

    with patch.object(update_package, "read_trusted_hmac_key", observed):
        code = update_package.main(args)
    if invalid_key:
        assert len(failures) == 1
        assert isinstance(failures[0], TrustedUpdateKeyError)
        assert failures[0].args == ("Nieprawidłowy format pliku klucza HMAC",)
    elif failures:
        raise failures[0]
    return code


def _run_build(output_dir, key_file, payload_path, diff_path, integrity_path):
    exit_code = _invoke_cli(
        [
            "build",
            "--output-dir",
            str(output_dir),
            "--package-id",
            "pkg-1",
            "--version",
            "2024.04",
            "--platform",
            "linux-x86_64",
            "--runtime",
            "desktop",
            "--payload",
            str(payload_path),
            "--diff",
            str(diff_path),
            "--base-id",
            "pkg-1@2024.03",
            "--integrity-manifest",
            str(integrity_path),
            "--metadata",
            json.dumps({"required_modules": ["oem_updater"]}),
            "--key-file",
            str(key_file),
            "--key-id",
            "build-key",
        ]
    )

    _assert_build(exit_code)


def _assert_build(exit_code: int) -> None:
    assert exit_code == 0


def _check_signed_package(output_dir: Path, key_file: Path) -> None:
    manifest_path = output_dir / "manifest.json"
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifacts"][0]["type"] == "full"
    assert any(artifact["type"] == "diff" for artifact in manifest["artifacts"])
    assert manifest["signature"]["key_id"] == "build-key"

    assert manifest["metadata"] == {"required_modules": ["oem_updater"]}
    assert manifest["artifacts"][1]["base_id"] == "pkg-1@2024.03"
    _check_verification(output_dir, key_file, manifest)


def _check_verification(output_dir: Path, key_file: Path, manifest: dict) -> None:
    args = ["verify", "--package-dir", str(output_dir), "--key-file", str(key_file)]
    assert _invoke_cli(args) == 0

    # Each denial starts from a verified package and restores the original bytes.
    for name in ("payload.tar", "payload.diff", "integrity.json"):
        artifact = output_dir / name
        original = artifact.read_bytes()
        artifact.write_bytes(original + b"!")
        assert _invoke_cli(args) != 0
        artifact.write_bytes(original)

    path = output_dir / "manifest.json"
    original = path.read_bytes()
    for field in ("metadata", "signature"):
        path.write_text(json.dumps({**manifest, field: {}}), encoding="utf-8")
        assert _invoke_cli(args) != 0
    from bot_core.security.signing import build_hmac_signature

    for descriptor in (
        {},
        {"path": "../inventory", "sha256": "0" * 64},
        {"path": "absent", "sha256": "0" * 64},
    ):
        signed = {**manifest, "integrity_manifest": descriptor}
        del signed["signature"]
        signed["signature"] = build_hmac_signature(
            signed, key=b"synthetic-producer-key", key_id="build-key"
        )
        path.write_text(json.dumps(signed), encoding="utf-8")
        assert _invoke_cli(args) == 1
    path.write_bytes(original)
    assert _invoke_cli(args) == 0
    key_file.write_bytes(b"utf8:other-synthetic-key")
    assert _invoke_cli(args) != 0
    key_file.write_bytes(b"hex:invalid")
    assert _invoke_cli(args, invalid_key=True) != 0


def test_verify_package_fails_without_manifest(tmp_path: Path) -> None:
    package_dir = tmp_path / "missing"
    package_dir.mkdir()

    exit_code = update_package.main(
        [
            "verify",
            "--package-dir",
            str(package_dir),
        ]
    )

    assert exit_code == 1


@pytest.mark.parametrize("option", ["--key", "--signing-key"])
def test_update_builders_redact_historical_secret_argument(option, capsys) -> None:
    from scripts.build import prepare_update_package

    marker = "synthetic-argument-marker"
    if option == "--key":
        main = update_package.main
        args = ["verify", "--package-dir", "unused"]
    else:
        main = prepare_update_package.main
        args = [
            "--target-dir",
            "unused",
            "--package-id",
            "demo",
            "--version",
            "1",
            "--platform",
            "linux",
            "--runtime",
            "desktop",
        ]
    with pytest.raises(SystemExit) as stopped:
        main([*args, f"{option}={marker}"])
    assert stopped.value.code == 2
    report = capsys.readouterr()
    assert marker not in report.out + report.err


def test_scan_packages_reports_results(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    payload_path = _write_file(tmp_path / "payload.tar", "payload")
    package_dir = tmp_path / "pkg"

    exit_code = update_package.main(
        [
            "build",
            "--output-dir",
            str(package_dir),
            "--package-id",
            "pkg-123",
            "--version",
            "1.0.0",
            "--platform",
            "linux",
            "--runtime",
            "desktop",
            "--payload",
            str(payload_path),
        ]
    )
    assert exit_code == 0
    capfd.readouterr()  # wyczyść stdout po komendzie build

    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    broken_dir.joinpath("manifest.json").write_text('{"invalid": }', encoding="utf-8")

    scan_code = update_package.main(
        [
            "scan",
            "--packages-dir",
            str(tmp_path),
        ]
    )
    assert scan_code == 0

    captured = capfd.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    entries = {entry["id"]: entry for entry in payload["packages"] if entry.get("status") == "ok"}
    assert "pkg-123" in entries
    assert entries["pkg-123"]["version"] == "1.0.0"

    errors = [entry for entry in payload["packages"] if entry.get("status") == "error"]
    assert errors and "manifest" in errors[0]["error"].lower()


@pytest.mark.parametrize("size", [1048575, 1048576, 1048577, 2 * 1048576])
def test_inventory_build_boundary(tmp_path, size):
    payload = _write_file(tmp_path / "data", "sample")
    inventory = tmp_path / "list.json"
    inventory.write_bytes(b'{"files":[]}'.ljust(size, b" "))
    output = tmp_path / "out"
    key = write_test_key(tmp_path / "key", b"utf8:synthetic-producer-key")
    code = update_package.main(
        [
            "build",
            "--output-dir",
            str(output),
            "--package-id",
            "inventory",
            "--version",
            "1",
            "--platform",
            "desktop",
            "--runtime",
            "qt",
            "--payload",
            str(payload),
            "--integrity-manifest",
            str(inventory),
            "--key-file",
            str(key),
        ]
    )
    if size > 1048576:
        assert code == 1
        assert not output.exists()
        return
    assert code == 0
    args = ["verify", "--package-dir", str(output), "--key-file", str(key)]
    assert update_package.main(args) == 0
    (output / inventory.name).write_bytes(b"!" + inventory.read_bytes()[1:])
    assert update_package.main(args) == 1
