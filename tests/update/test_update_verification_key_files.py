from __future__ import annotations

import hashlib
import json
import sys
from io import BytesIO, TextIOWrapper

import pytest

from bot_core.security.signing import build_hmac_signature
from scripts import check_update_integrity, local_orchestrator
from scripts._offline_update_cli import (
    OfflineUpdateParser,
    add_release_key_options,
    read_release_key,
)


@pytest.fixture(params=["integrity", "orchestrator"])
def verifier(request, tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    if request.param == "integrity":
        return check_update_integrity.main, [str(tmp_path)], "--hmac-key", "text"
    monkeypatch.setattr(local_orchestrator, "_resolve_license_result", lambda _config: None)
    return (
        local_orchestrator.main,
        ["verify-update", "demo", "--manifest", str(manifest), "--bundle-dir", str(tmp_path)],
        "--signing-key",
        "raw",
    )


def test_diagnostics_and_signed_verification(verifier, tmp_path, capsys):
    main, args, option, encoding = verifier
    artifact = b"example payload"
    (tmp_path / "payload").write_bytes(artifact)
    manifest = {
        "version": "1",
        "platform": "linux",
        "runtime": "desktop",
        "artifacts": [
            {
                "path": "payload",
                "size": len(artifact),
                "sha384": hashlib.sha384(artifact).hexdigest(),
            }
        ],
    }
    key = b"test binary\x00\xff\n"
    key_file = tmp_path / "key"
    key_file.write_bytes(f"hex:{key.hex()}\n".encode() if encoding == "text" else key)
    signature = build_hmac_signature(manifest, key=key)
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, "signature": signature}))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["authenticity_verified"] is False
    assert main([*args, option + "-file", str(key_file)]) == 0
    assert json.loads(capsys.readouterr().out)["authenticity_verified"] is True


@pytest.mark.parametrize("with_equals", [False, True])
def test_legacy_value_is_rejected_without_echo(verifier, capsys, with_equals):
    main, args, option, _ = verifier
    marker = "test-marker-for-redaction"
    extras = [f"{option}={marker}"] if with_equals else [option, marker]
    with pytest.raises(SystemExit) as exc:
        main([*args, *extras])
    assert exc.value.code == 2
    assert marker not in capsys.readouterr().err


@pytest.mark.parametrize("material", [None, b"", b"x" * 4097])
def test_key_file_failure_precedes_verification(verifier, material, tmp_path):
    main, args, option, _ = verifier
    key_file = tmp_path / "key"
    if material is not None:
        key_file.write_bytes(material)
    with pytest.raises(SystemExit, match="HMAC"):
        main([*args, option + "-file", str(key_file)])


def test_multiple_key_file_options_are_rejected(verifier, capsys):
    main, args, option, _ = verifier
    with pytest.raises(SystemExit) as exc:
        main([*args, option + "-file", "first", option + "-file", "second"])
    assert exc.value.code == 2
    assert "second" not in capsys.readouterr().err


@pytest.mark.parametrize("invalid", [b"base64:Zg==!!!", b"hex:Z", b"hex:", b"\xff", b"\x00"])
def test_text_verifier_rejects_malformed_key_files(tmp_path, invalid):
    key_file = tmp_path / "key"
    key_file.write_bytes(invalid)
    with pytest.raises(SystemExit, match="HMAC"):
        check_update_integrity.main([str(tmp_path), "--hmac-key-file", str(key_file)])


@pytest.mark.parametrize(
    ("material", "expected"),
    [
        (b"abcd", b"i\xb7\x1d"),
        (b"hex:abcd", b"\xab\xcd"),
        (b"base64:abcd", b"i\xb7\x1d"),
        (b"utf8:abcd", b"abcd"),
    ],
)
def test_release_stdin_format_selection(monkeypatch, material, expected):
    parser = OfflineUpdateParser()
    add_release_key_options(parser)
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(material + b"\n")))
    args = parser.parse_args(["--signing-key-stdin", "--signing-key-id", "fixture"])
    assert read_release_key(args) == ("fixture", expected)


@pytest.mark.parametrize("configured", [False, True])
def test_import_ui_reports_authenticity_separately(tmp_path, configured):
    pytest.importorskip("PySide6.QtCore")
    from deploy.packaging.offline_package import build_offline_package
    from ui.backend.update_controller import OfflineUpdateController

    payload = tmp_path / "source"
    payload.mkdir()
    (payload / "artifact").write_bytes(b"synthetic data")
    package = tmp_path / "fixture.dudzianpkg"
    key = "test fixture signing bytes"
    build_offline_package(
        package_id="fixture",
        version="1",
        payload_dir=payload,
        output_path=package,
        signing_key=key.encode(),
    )
    controller = OfflineUpdateController()
    controller.packagesDirectory = str(tmp_path / "downloads")
    if configured:
        controller.setSigningKey(key)
    assert controller.importPackage(str(package))
    assert "Zaimportowano fixture 1" in controller.statusDetails
    assert ("Podpis pozostaje niezweryfikowany" in controller.statusDetails) is not configured
