from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from threading import Event, current_thread
from types import TracebackType
from typing import IO, Mapping

import pytest
from nacl.signing import SigningKey

from bot_core.security import license_service as license_service_module
from bot_core.security.clock import ClockService
from bot_core.security.fingerprint import sign_license_payload
from bot_core.security.license_service import (
    LicenseBundleError,
    LicenseRollbackDetectedError,
    LicenseService,
    LicenseSnapshot,
    LicenseStateTamperedError,
)


class StaticHwIdProvider:
    def __init__(self, value: str) -> None:
        self._value = value

    def read(self) -> str:
        return self._value


def _write_license_bundle(path: Path, payload: dict[str, object], signing_key: SigningKey) -> None:
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signature_bytes = signing_key.sign(payload_bytes).signature
    bundle = {
        "payload_b64": base64.b64encode(payload_bytes).decode("ascii"),
        "signature_b64": base64.b64encode(signature_bytes).decode("ascii"),
    }
    path.write_text(json.dumps(bundle), encoding="utf-8")


@pytest.fixture()
def license_service(tmp_path: Path) -> tuple[LicenseService, Path, SigningKey, Path, str]:
    signing_key = SigningKey.generate()
    verify_key_hex = signing_key.verify_key.encode().hex()
    hwid = "TEST-HWID-001"
    state_path = tmp_path / "clock.json"
    status_path = tmp_path / "status.json"
    audit_path = tmp_path / "audit.log"
    binding_secret = tmp_path / "binding.key"
    clock = ClockService(state_path=state_path, today_provider=lambda: date(2025, 7, 2))
    service = LicenseService(
        verify_key_hex=verify_key_hex,
        state_path=state_path,
        status_path=status_path,
        audit_log_path=audit_path,
        clock_service=clock,
        hwid_provider=StaticHwIdProvider(hwid),
        binding_secret_path=binding_secret,
    )
    return service, status_path, signing_key, binding_secret, hwid


def _sample_payload(sequence: int, issued_at: str) -> dict[str, object]:
    return {
        "license_id": "DUD-2025-00123",
        "edition": "pro",
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
        "strategies": {"trend_d1": True},
        "runtime": {"auto_trader": True},
        "modules": {"futures": True},
        "limits": {
            "max_paper_controllers": 1,
            "max_live_controllers": 0,
            "max_concurrent_bots": 2,
            "max_alert_channels": 2,
        },
        "holder": {"name": "QA"},
        "issued_at": issued_at,
        "maintenance_until": "2025-12-31",
        "trial": {"enabled": False, "expires_at": None},
        "seats": 1,
        "hwid": "TEST-HWID-001",
        "sequence": sequence,
    }


def test_license_snapshot_is_signed_and_blocks_rollback(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
) -> None:
    service, status_path, signing_key, _, _ = license_service
    payload = _sample_payload(sequence=5, issued_at="2025-07-01T00:00:00Z")
    bundle_path = tmp_path / "license.json"
    _write_license_bundle(bundle_path, payload, signing_key)

    snapshot = service.load_from_file(bundle_path)
    assert snapshot.capabilities.license_id == payload["license_id"]
    assert snapshot.payload_sha256 == snapshot.payload_sha256.lower()

    status_document = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_document["payload_sha256"] == snapshot.payload_sha256
    assert "signature" in status_document
    assert status_document["signature"]["algorithm"] == "HMAC-SHA384"

    newer_payload = _sample_payload(sequence=6, issued_at="2025-08-01T00:00:00Z")
    newer_path = tmp_path / "license_new.json"
    _write_license_bundle(newer_path, newer_payload, signing_key)
    service.load_from_file(newer_path)

    older_payload = _sample_payload(sequence=3, issued_at="2024-06-01T00:00:00Z")
    older_path = tmp_path / "license_old.json"
    _write_license_bundle(older_path, older_payload, signing_key)
    with pytest.raises(LicenseRollbackDetectedError):
        service.load_from_file(older_path)


def test_license_snapshot_requires_hardware_wallet_flag(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
) -> None:
    service, status_path, signing_key, _, _ = license_service
    payload = _sample_payload(sequence=8, issued_at="2025-09-01T00:00:00Z")
    payload["security"] = {"require_hardware_wallet_for_outgoing": True}
    bundle_path = tmp_path / "hw.json"
    _write_license_bundle(bundle_path, payload, signing_key)

    snapshot = service.load_from_file(bundle_path)
    assert snapshot.requires_hardware_wallet is True
    assert snapshot.capabilities.require_hardware_wallet_for_outgoing is True

    status_document = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_document["security"]["requires_hardware_wallet_for_outgoing"] is True


def test_tampering_with_status_file_is_detected(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
) -> None:
    service, status_path, signing_key, _, _ = license_service
    payload = _sample_payload(sequence=10, issued_at="2025-07-01T00:00:00Z")
    bundle_path = tmp_path / "tamper.json"
    _write_license_bundle(bundle_path, payload, signing_key)
    service.load_from_file(bundle_path)

    tampered = json.loads(status_path.read_text(encoding="utf-8"))
    tampered["monotonic"]["sequence"] = 999
    status_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(LicenseStateTamperedError):
        service.load_from_file(bundle_path)


@pytest.mark.parametrize("content", [b"{", b"[]", b"null", b"\xff"])
def test_rollback_status_loader_refuses_malformed_existing_document(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str], content: bytes
) -> None:
    service, status_path, _, _, _ = license_service
    status_path.write_bytes(content)

    with pytest.raises(LicenseStateTamperedError):
        service._load_status_document()

    assert status_path.read_bytes() == content


def test_rollback_status_loader_refuses_read_error(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, status_path, _, _, _ = license_service
    status_path.write_text("{}", encoding="utf-8")
    original_read = Path.read_text

    def read_text(path: Path, *args, **kwargs) -> str:
        if path == status_path:
            raise PermissionError("fixture read failure")
        return original_read(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", read_text)
        with pytest.raises(LicenseStateTamperedError):
            service._load_status_document()

    assert status_path.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("effective_date", "invalid-date"),
        ("payload_sha256", "invalid-digest"),
        ("issued_at", "invalid-date"),
        ("sequence", "invalid-sequence"),
    ],
)
def test_rollback_status_parser_rejects_invalid_monotonic_data(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str], key: str, value: str
) -> None:
    service, _, _, _, _ = license_service
    payload = {"effective_date": "2025-07-02", "payload_sha256": "ab" * 32, key: value}

    with pytest.raises(LicenseStateTamperedError):
        service._parse_monotonic_payload(payload)


@pytest.mark.parametrize("content", [b"{", b"{}", b'{"last_seen_date":"invalid-date"}'])
def test_license_clock_refuses_invalid_existing_state(tmp_path: Path, content: bytes) -> None:
    state_path = tmp_path / "clock.json"
    state_path.write_bytes(content)
    clock = ClockService(state_path=state_path, today_provider=lambda: date(2025, 7, 2))

    with pytest.raises(RuntimeError, match="stanu zegara licencji"):
        clock.effective_today()

    assert state_path.read_bytes() == content


def test_signed_invalid_active_trial_preserves_license_state(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str], tmp_path: Path
) -> None:
    service, status_path, signing_key, _, _ = license_service
    bundle_path = tmp_path / "license.lic"
    payload = _sample_payload(sequence=5, issued_at="2025-07-01")
    _write_license_bundle(bundle_path, payload, signing_key)
    service.load_from_file(bundle_path)
    paths = (status_path, tmp_path / "clock.json", tmp_path / "audit.log")
    original_data = [path.read_bytes() for path in paths]

    payload["trial"] = {"enabled": True, "expires_at": "invalid-date"}
    _write_license_bundle(bundle_path, payload, signing_key)

    with pytest.raises(LicenseBundleError, match="trial.expires_at"):
        service.load_from_file(bundle_path)

    assert [path.read_bytes() for path in paths] == original_data


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("status.json", b"{}"),
        ("status.json", b'{"monotonic":{}}'),
        ("clock.json", b'{"last_seen_date":"invalid-date"}'),
    ],
)
def test_invalid_persisted_history_refused_without_replacing_license_state(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
    name: str,
    content: bytes,
) -> None:
    service, status_path, signing_key, _, _ = license_service
    bundle_path = tmp_path / "license.lic"
    payload = _sample_payload(sequence=5, issued_at="2025-07-01")
    _write_license_bundle(bundle_path, payload, signing_key)
    service.load_from_file(bundle_path)
    (tmp_path / name).write_bytes(content)
    paths = (status_path, tmp_path / "clock.json", tmp_path / "audit.log")
    original_data = [path.read_bytes() for path in paths]

    with pytest.raises(LicenseStateTamperedError):
        service.load_from_file(bundle_path)

    assert [path.read_bytes() for path in paths] == original_data


def test_concurrent_load_verifies_against_latest_committed_status(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, status_path, signing_key, binding_secret, hwid = license_service
    initial = tmp_path / "initial.lic"
    newer = tmp_path / "newer.lic"
    preceding = tmp_path / "preceding.lic"
    _write_license_bundle(initial, _sample_payload(5, "2025-05-01"), signing_key)
    _write_license_bundle(newer, _sample_payload(7, "2025-07-01"), signing_key)
    _write_license_bundle(preceding, _sample_payload(6, "2025-06-01"), signing_key)
    service.load_from_file(initial)

    concurrent_service = LicenseService(
        verify_key_hex=signing_key.verify_key.encode().hex(),
        state_path=tmp_path / "clock.json",
        status_path=status_path,
        audit_log_path=tmp_path / "audit.log",
        today_provider=lambda: date(2025, 7, 2),
        hwid_provider=StaticHwIdProvider(hwid),
        binding_secret_path=binding_secret,
    )
    before_commit = Event()
    waiting_to_verify = Event()
    allow_commit = Event()
    real_lock = license_service_module._LICENSE_STATE_LOCK
    original_write = service._write_status_snapshot

    class ObservedLock:
        def __enter__(self) -> None:
            if current_thread().name.startswith("verify-preceding"):
                waiting_to_verify.set()
            real_lock.acquire()

        def __exit__(self, *exc_info: object) -> None:
            real_lock.release()

    def write_status(
        snapshot: LicenseSnapshot,
        *,
        status_path: Path,
        history: Mapping[str, license_service_module._HistoryBounds],
        local_projection: Mapping[str, object] | None,
    ) -> None:
        before_commit.set()
        assert allow_commit.wait(5)
        original_write(
            snapshot, status_path=status_path, history=history, local_projection=local_projection
        )

    monkeypatch.setattr(license_service_module, "_LICENSE_STATE_LOCK", ObservedLock())
    monkeypatch.setattr(service, "_write_status_snapshot", write_status)

    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="commit-newer") as publisher,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify-preceding") as verifier,
    ):
        accepted = publisher.submit(service.load_from_file, newer)
        try:
            assert before_commit.wait(5)
            refused = verifier.submit(concurrent_service.load_from_file, preceding)
            assert waiting_to_verify.wait(5)
        finally:
            allow_commit.set()

        snapshot = accepted.result(timeout=5)
        with pytest.raises(LicenseRollbackDetectedError):
            refused.result(timeout=5)

    document = json.loads(status_path.read_text(encoding="utf-8"))
    assert document["monotonic"]["sequence"] == 7
    assert document["monotonic"]["payload_sha256"] == snapshot.payload_sha256


def test_status_file_write_is_atomic(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, status_path, signing_key, _, _ = license_service

    initial_payload = _sample_payload(sequence=2, issued_at="2025-05-01T00:00:00Z")
    initial_bundle_path = tmp_path / "initial.json"
    _write_license_bundle(initial_bundle_path, initial_payload, signing_key)
    service.load_from_file(initial_bundle_path)

    original_content = status_path.read_text(encoding="utf-8")
    original_document = json.loads(original_content)
    assert original_document["signature"]["algorithm"] == "HMAC-SHA384"

    newer_payload = _sample_payload(sequence=3, issued_at="2025-06-01T00:00:00Z")
    newer_bundle_path = tmp_path / "newer.json"
    _write_license_bundle(newer_bundle_path, newer_payload, signing_key)

    tmp_status_path = status_path.with_suffix(status_path.suffix + ".tmp")
    original_replace = Path.replace

    def failing_replace(self: Path, target: Path) -> Path:  # pragma: no cover - patched for test
        if self == tmp_status_path and target == status_path:
            raise OSError("Simulated interruption")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(OSError):
        service.load_from_file(newer_bundle_path)

    monkeypatch.undo()

    assert status_path.read_text(encoding="utf-8") == original_content
    assert not tmp_status_path.exists()

    service.load_from_file(newer_bundle_path)
    updated_document = json.loads(status_path.read_text(encoding="utf-8"))
    assert updated_document["signature"]["algorithm"] == "HMAC-SHA384"


def test_previous_status_digest_is_case_insensitive(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
) -> None:
    service, status_path, signing_key, binding_secret, hwid = license_service

    initial_payload = _sample_payload(sequence=7, issued_at="2025-05-01T00:00:00Z")
    bundle_path = tmp_path / "initial.json"
    _write_license_bundle(bundle_path, initial_payload, signing_key)
    service.load_from_file(bundle_path)

    status_document = json.loads(status_path.read_text(encoding="utf-8"))
    status_document["payload_sha256"] = status_document["payload_sha256"].upper()
    status_document.pop("history")
    status_document.pop("history_version")
    status_document.pop("history_layout")
    monotonic = status_document["monotonic"]
    monotonic.pop("hwid", None)
    monotonic["payload_sha256"] = monotonic["payload_sha256"].upper()
    status_document["signature"] = dict(
        sign_license_payload(
            monotonic,
            fingerprint=hwid,
            secret_path=binding_secret,
        )
    )
    status_path.write_text(
        json.dumps(status_document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    newer_payload = _sample_payload(sequence=8, issued_at="2025-06-01T00:00:00Z")
    newer_path = tmp_path / "newer.json"
    _write_license_bundle(newer_path, newer_payload, signing_key)

    updated_snapshot = service.load_from_file(newer_path)

    updated_document = json.loads(status_path.read_text(encoding="utf-8"))
    assert updated_document["payload_sha256"] == updated_snapshot.payload_sha256
    assert updated_document["payload_sha256"].islower()


def test_status_file_partial_write_failure_is_rolled_back(
    license_service: tuple[LicenseService, Path, SigningKey, Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, status_path, signing_key, _, _ = license_service

    initial_payload = _sample_payload(sequence=4, issued_at="2025-05-15T00:00:00Z")
    initial_bundle_path = tmp_path / "initial.json"
    _write_license_bundle(initial_bundle_path, initial_payload, signing_key)
    service.load_from_file(initial_bundle_path)

    original_content = status_path.read_text(encoding="utf-8")

    newer_payload = _sample_payload(sequence=5, issued_at="2025-06-01T00:00:00Z")
    newer_bundle_path = tmp_path / "newer.json"
    _write_license_bundle(newer_bundle_path, newer_payload, signing_key)

    tmp_status_path = status_path.with_suffix(status_path.suffix + ".tmp")
    original_open = Path.open

    class FailingWriter:
        def __init__(self, handle: IO[str]) -> None:
            self._handle = handle

        def __enter__(self) -> "FailingWriter":
            self._handle.__enter__()
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            self._handle.__exit__(exc_type, exc, tb)

        def write(self, data: str) -> int:
            # zapisz kawałek, aby w pliku tymczasowym pojawił się częściowy JSON
            self._handle.write(data[:10])
            raise OSError("Simulated write failure")

        def flush(self) -> None:
            self._handle.flush()

        def fileno(self) -> int:
            return self._handle.fileno()

    def failing_open(self: Path, *args, **kwargs):  # type: ignore[override]
        handle = original_open(self, *args, **kwargs)
        if self == tmp_status_path:
            return FailingWriter(handle)
        return handle

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(OSError):
        service.load_from_file(newer_bundle_path)

    monkeypatch.undo()

    assert status_path.read_text(encoding="utf-8") == original_content
    assert not tmp_status_path.exists()

    service.load_from_file(newer_bundle_path)
    updated_document = json.loads(status_path.read_text(encoding="utf-8"))
    assert updated_document["signature"]["algorithm"] == "HMAC-SHA384"
