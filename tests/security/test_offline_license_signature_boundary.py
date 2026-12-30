"""Synthetic regression tests for offline license signature verification."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from bot_core.security import fingerprint as fingerprint_module
from bot_core.security.hwid import HwIdProviderError
from bot_core.security.license_service import (
    LicenseService,
    LicenseSignatureError,
    LicenseStateTamperedError,
)


class _UnavailableHwId:
    def read(self) -> str:
        raise HwIdProviderError("Synthetic fixture has no hardware identity")


def _service(tmp_path: Path, signing_key: SigningKey) -> LicenseService:
    return LicenseService(
        verify_key_hex=signing_key.verify_key.encode().hex(),
        state_path=tmp_path / "state.json",
        status_path=tmp_path / "status.json",
        audit_log_path=tmp_path / "audit.jsonl",
        hwid_provider=_UnavailableHwId(),
        binding_secret_path=tmp_path / "binding.key",
    )


def _write_bundle(tmp_path: Path, payload: bytes, signature: bytes) -> Path:
    path = tmp_path / "fixture.lic"
    path.write_text(
        json.dumps(
            {
                "payload_b64": base64.b64encode(payload).decode("ascii"),
                "signature_b64": base64.b64encode(signature).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("signature_length", [0, 1, 63, 64, 65])
def test_invalid_signature_rejected_before_license_state_changes(
    tmp_path: Path, signature_length: int
) -> None:
    signing_key = SigningKey.generate()
    payload = b'{"license_id":"SYNTHETIC-ONLY","environments":["paper"]}'
    bundle = _write_bundle(tmp_path, payload, b"x" * signature_length)

    with pytest.raises(LicenseSignatureError):
        _service(tmp_path, signing_key).load_from_file(bundle)

    assert not (tmp_path / "state.json").exists()
    assert not (tmp_path / "status.json").exists()
    assert not (tmp_path / "audit.jsonl").exists()


def test_altered_payload_with_genuine_signature_rejected(tmp_path: Path) -> None:
    signing_key = SigningKey.generate()
    original = b'{"license_id":"SYNTHETIC-ONLY","environments":["paper"]}'
    changed = b'{"license_id":"SYNTHETIC-ONLY","environments":["live"]}'
    bundle = _write_bundle(tmp_path, changed, signing_key.sign(original).signature)

    with pytest.raises(LicenseSignatureError):
        _service(tmp_path, signing_key).load_from_file(bundle)

    assert not (tmp_path / "state.json").exists()
    assert not (tmp_path / "status.json").exists()
    assert not (tmp_path / "audit.jsonl").exists()


def test_genuine_signature_preserves_offline_license_loading(tmp_path: Path) -> None:
    signing_key = SigningKey.generate()
    payload = b'{"license_id":"SYNTHETIC-ONLY","environments":["paper"]}'
    bundle = _write_bundle(tmp_path, payload, signing_key.sign(payload).signature)

    service = _service(tmp_path, signing_key)
    snapshot = service.load_from_file(bundle, expected_hwid="fixture-device")

    assert snapshot.capabilities.license_id == "SYNTHETIC-ONLY"
    assert snapshot.capabilities.environments == frozenset({"paper"})
    assert (tmp_path / "state.json").exists()
    assert (tmp_path / "status.json").exists()


def test_existing_status_refused_when_fingerprint_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fingerprint_module, "get_local_fingerprint", lambda: "fixture-device")
    monkeypatch.setattr(fingerprint_module, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint_module, "_store_secret_in_keyring", lambda secret: False)
    signing_key = SigningKey.generate()
    payload = b'{"license_id":"SYNTHETIC-ONLY","environments":["paper"]}'
    bundle = _write_bundle(tmp_path, payload, signing_key.sign(payload).signature)
    service = _service(tmp_path, signing_key)
    snapshot = service.load_from_file(bundle, expected_hwid="fixture-device")
    reloaded = service.load_from_file(bundle, expected_hwid="fixture-device")
    assert reloaded.payload_sha256 == snapshot.payload_sha256
    paths = (tmp_path / "status.json", tmp_path / "state.json", tmp_path / "audit.jsonl")
    original_data = [path.read_bytes() for path in paths]

    with pytest.raises(LicenseStateTamperedError, match="Brak fingerprintu"):
        service.load_from_file(bundle)

    assert [path.read_bytes() for path in paths] == original_data


def test_non_object_status_refused_without_replacing_status_or_writing_audit(
    tmp_path: Path,
) -> None:
    signing_key = SigningKey.generate()
    payload = b'{"license_id":"SYNTHETIC-ONLY","environments":["paper"]}'
    bundle = _write_bundle(tmp_path, payload, signing_key.sign(payload).signature)
    status = tmp_path / "status.json"
    malformed_status = '["malformed status fixture"]'
    status.write_text(malformed_status, encoding="utf-8")

    with pytest.raises(LicenseStateTamperedError, match="obiektem JSON"):
        _service(tmp_path, signing_key).load_from_file(bundle, expected_hwid="fixture-device")

    assert status.read_text(encoding="utf-8") == malformed_status
    assert not (tmp_path / "audit.jsonl").exists()
