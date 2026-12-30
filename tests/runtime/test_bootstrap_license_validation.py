import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path
from threading import Event
from typing import Iterator, Mapping, Sequence

import pytest
import yaml
from nacl.signing import SigningKey

from bot_core.alerts import AlertSeverity, get_alert_dispatcher
from bot_core.exchanges.base import Environment, ExchangeAdapter, ExchangeCredentials
from bot_core.runtime import bootstrap as runtime_bootstrap
from bot_core.runtime.bootstrap import bootstrap_environment
from bot_core.security import SecretManager, SecretStorage
from bot_core.security.capabilities import LicenseCapabilities, build_capabilities_from_payload
from bot_core.security.fingerprint import SecuritySignals
from bot_core.security.guards import (
    CapabilityGuard,
    LicenseCapabilityError,
    get_capability_guard,
    install_capability_guard,
    reset_capability_guard,
)
from bot_core.security.license_service import (
    LicenseBundleError,
    LicenseRollbackDetectedError,
    LicenseService,
    LicenseStateTamperedError,
)
from bot_core.security.signing import build_hmac_signature

from scripts import manage_license
from tests._exchange_adapter_helpers import StubExchangeAdapter


LICENSE_KEY = bytes.fromhex("7d" * 32)
FINGERPRINT_KEY = bytes.fromhex("4c" * 32)
REVOCATION_KEY = bytes.fromhex("3a" * 32)
OFFLINE_PATH_ENV = "BOT_CORE_LICENSE_PATH"
OFFLINE_KEY_ENV = "BOT_CORE_LICENSE_PUBLIC_KEY"


class _MemorySecretStorage(SecretStorage):
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get_secret(self, key: str) -> str | None:
        return self._store.get(key)

    def set_secret(self, key: str, value: str) -> None:
        self._store[key] = value

    def delete_secret(self, key: str) -> None:
        self._store.pop(key, None)


def _write_keys(path: Path, *, key_id: str, secret: bytes) -> Path:
    payload = {"keys": {key_id: f"hex:{secret.hex()}"}}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _write_revocations(
    path: Path,
    *,
    revoked: Sequence[object],
    generated_at: str | None = None,
    sign: bool = False,
    key_id: str = "rev-1",
) -> Path:
    entries: list[dict[str, object]] = []
    for value in revoked:
        if isinstance(value, Mapping):
            entry = {**value}
        else:
            entry = {"license_id": value}
        entries.append(entry)
    payload: dict[str, object] = {"revoked": entries}
    if generated_at:
        payload["generated_at"] = generated_at
    if sign:
        signature = build_hmac_signature(
            payload,
            key=REVOCATION_KEY,
            algorithm="HMAC-SHA384",
            key_id=key_id,
        )
        document: dict[str, object] = {"payload": payload, "signature": signature}
    else:
        document = payload
    revocation_path = path / "revocations.json"
    revocation_path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return revocation_path


def _write_revocation_keys(path: Path, *, key_id: str = "rev-1") -> Path:
    payload = {"keys": {key_id: f"hex:{REVOCATION_KEY.hex()}"}}
    output = path / "revocation_keys.json"
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return output


def _build_signed_license(
    base: Path,
    *,
    fingerprint_value: str = "abcd",
    issued_at: str | None = None,
    expires_at: str | None = None,
    license_id: str = "lic-bootstrap",
) -> Mapping[str, str]:
    fingerprint_payload = {
        "version": 1,
        "collected_at": "2024-02-01T12:00:00Z",
        "components": {},
        "component_digests": {},
        "fingerprint": {"algorithm": "sha256", "value": fingerprint_value},
    }
    fingerprint_signature = build_hmac_signature(
        fingerprint_payload,
        key=FINGERPRINT_KEY,
        algorithm="HMAC-SHA384",
        key_id="fp-1",
    )
    issued = issued_at or "2024-02-01T00:00:00Z"
    expires = expires_at or "2040-02-01T00:00:00Z"
    license_payload = {
        "schema": "core.oem.license",
        "schema_version": "1.0",
        "issued_at": issued,
        "expires_at": expires,
        "issuer": "qa",
        "profile": "paper",
        "license_id": license_id,
        "fingerprint": fingerprint_payload["fingerprint"],
        "fingerprint_payload": fingerprint_payload,
        "fingerprint_signature": fingerprint_signature,
    }
    license_signature = build_hmac_signature(
        license_payload,
        key=LICENSE_KEY,
        algorithm="HMAC-SHA384",
        key_id="lic-1",
    )
    license_document = {"payload": license_payload, "signature": license_signature}
    fingerprint_document = {"payload": fingerprint_payload, "signature": fingerprint_signature}

    license_path = base / "license.json"
    fingerprint_path = base / "fingerprint.json"
    license_path.write_text(json.dumps(license_document, ensure_ascii=False), encoding="utf-8")
    fingerprint_path.write_text(
        json.dumps(fingerprint_document, ensure_ascii=False), encoding="utf-8"
    )

    license_keys_path = _write_keys(base / "license_keys.json", key_id="lic-1", secret=LICENSE_KEY)
    fingerprint_keys_path = _write_keys(
        base / "fingerprint_keys.json", key_id="fp-1", secret=FINGERPRINT_KEY
    )

    return {
        "license_path": str(license_path),
        "fingerprint_path": str(fingerprint_path),
        "license_keys_path": str(license_keys_path),
        "fingerprint_keys_path": str(fingerprint_keys_path),
    }


def _write_core_config(
    tmp_path: Path, *, license_paths: Mapping[str, object], metrics_enabled: bool = False
) -> Path:
    config = {
        "risk_profiles": {
            "balanced": {
                "max_daily_loss_pct": 0.05,
                "max_position_pct": 0.1,
                "target_volatility": 0.1,
                "max_leverage": 3.0,
                "stop_loss_atr_multiple": 1.5,
                "max_open_positions": 3,
                "hard_drawdown_pct": 0.1,
            }
        },
        "environments": {
            "paper_stub": {
                "exchange": "stub",
                "environment": "paper",
                "keychain_key": "paper_key",
                "credential_purpose": "trading",
                "data_cache_path": str(tmp_path / "cache"),
                "risk_profile": "balanced",
                "alert_channels": [],
            }
        },
        "alerts": {},
        "permission_profiles": {},
        "license": dict(license_paths),
    }
    if metrics_enabled:
        config["runtime"] = {"metrics_service": {"enabled": True}}
    config_path = tmp_path / "core.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def _secret_manager_with_credentials() -> SecretManager:
    storage = _MemorySecretStorage()
    manager = SecretManager(storage)
    manager.store_exchange_credentials(
        "paper_key",
        ExchangeCredentials(
            key_id="demo",
            secret="secret",
            environment=Environment.PAPER,
            permissions=("trade",),
        ),
    )
    return manager


def _bootstrap(tmp_path: Path, *, mutate_license=None, monkeypatch=None, license_settings=None):
    license_paths = _build_signed_license(tmp_path)
    if mutate_license is not None:
        mutate_license(Path(license_paths["license_path"]))
    combined_license = dict(license_paths)
    if license_settings:
        combined_license.update(license_settings)
    config_path = _write_core_config(tmp_path, license_paths=combined_license)
    adapter_factories = {
        "stub": lambda credentials, **kwargs: StubExchangeAdapter(credentials),
    }
    if monkeypatch is not None:

        class _RouterStub:
            def register(self, *_args, **_kwargs):
                return None

            def dispatch(self, *_args, **_kwargs):
                return None

        monkeypatch.setattr(
            "bot_core.runtime.bootstrap.build_alert_channels",
            lambda **_kwargs: ({}, _RouterStub(), None),
        )
    return bootstrap_environment(
        "paper_stub",
        config_path=config_path,
        secret_manager=_secret_manager_with_credentials(),
        adapter_factories=adapter_factories,
    )


def _corrupt_oem_signature(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["signature"]["value"] = "tampered"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def test_bootstrap_environment_rejects_invalid_license(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(OFFLINE_PATH_ENV, raising=False)
    monkeypatch.delenv(OFFLINE_KEY_ENV, raising=False)
    dispatcher = get_alert_dispatcher()
    captured: list = []
    token = dispatcher.register(lambda event: captured.append(event))
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(tmp_path, mutate_license=_corrupt_oem_signature, monkeypatch=monkeypatch)
    finally:
        dispatcher.unregister(token)
    assert captured
    assert captured[0].severity == AlertSeverity.CRITICAL


def test_bootstrap_environment_rejects_expired_license(tmp_path: Path, monkeypatch) -> None:
    def _expire_license(path: Path) -> None:
        document = json.loads(path.read_text(encoding="utf-8"))
        document["payload"]["expires_at"] = "2010-01-01T00:00:00Z"
        document["payload"]["issued_at"] = "2009-01-01T00:00:00Z"
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    dispatcher = get_alert_dispatcher()
    captured: list = []
    token = dispatcher.register(lambda event: captured.append(event))
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(tmp_path, mutate_license=_expire_license, monkeypatch=monkeypatch)
    finally:
        dispatcher.unregister(token)

    assert captured
    assert any(
        any("wygas" in err.lower() for err in (event.context or {}).get("errors", []))
        for event in captured
    )


def test_bootstrap_environment_accepts_valid_license(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(OFFLINE_PATH_ENV, raising=False)
    monkeypatch.delenv(OFFLINE_KEY_ENV, raising=False)
    dispatcher = get_alert_dispatcher()
    events: list = []
    token = dispatcher.register(lambda event: events.append(event))
    try:
        context = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    finally:
        dispatcher.unregister(token)
    assert context.environment.name == "paper_stub"
    assert context.license_validation.is_valid
    assert context.license_validation.fingerprint
    assert context.license_validation.profile == "paper"
    assert context.license_validation.issuer == "qa"
    assert context.license_validation.schema == "core.oem.license"
    assert context.license_validation.schema_version == "1.0"
    assert context.license_validation.license_id == "lic-bootstrap"
    assert context.license_validation.revocation_status == "skipped"
    assert context.license_validation.revocation_checked is False
    assert context.license_validation.revocation_reason is None
    assert context.license_validation.revocation_revoked_at is None
    assert context.capability_guard is None
    assert any(event.severity in {AlertSeverity.INFO, AlertSeverity.WARNING} for event in events)


def test_bootstrap_environment_rejects_revoked_license(tmp_path: Path, monkeypatch) -> None:
    revocation_path = _write_revocations(
        tmp_path,
        revoked=[
            {
                "license_id": "lic-bootstrap",
                "reason": "Klucz unieważniony",
                "revoked_at": "2024-06-30T18:30:00Z",
            }
        ],
        generated_at="2024-07-01T00:00:00Z",
        sign=True,
        key_id="rev-main",
    )
    revocation_keys_path = _write_revocation_keys(tmp_path, key_id="rev-main")
    dispatcher = get_alert_dispatcher()
    captured: list = []
    token = dispatcher.register(lambda event: captured.append(event))
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(
                tmp_path,
                monkeypatch=monkeypatch,
                license_settings={
                    "revocation_list_path": str(revocation_path),
                    "revocation_required": True,
                    "revocation_list_max_age_hours": 43800,
                    "revocation_keys_path": str(revocation_keys_path),
                    "revocation_signature_required": True,
                },
            )
    finally:
        dispatcher.unregister(token)

    assert captured
    assert any(
        any("odwołań" in err for err in (event.context or {}).get("errors", []))
        for event in captured
    )
    assert any(
        (event.context or {}).get("revocation_reason") == "Klucz unieważniony" for event in captured
    )
    assert any(
        (event.context or {}).get("revocation_revoked_at") == "2024-06-30T18:30:00+00:00"
        for event in captured
    )


def test_bootstrap_environment_accepts_clear_revocation_list(tmp_path: Path, monkeypatch) -> None:
    revocation_path = _write_revocations(
        tmp_path,
        revoked=["other"],
        generated_at="2024-07-01T12:00:00Z",
        sign=True,
        key_id="rev-main",
    )
    revocation_keys_path = _write_revocation_keys(tmp_path, key_id="rev-main")
    dispatcher = get_alert_dispatcher()
    events: list = []
    token = dispatcher.register(lambda event: events.append(event))
    try:
        context = _bootstrap(
            tmp_path,
            monkeypatch=monkeypatch,
            license_settings={
                "revocation_list_path": str(revocation_path),
                "revocation_required": True,
                "revocation_list_max_age_hours": 43800,
                "revocation_keys_path": str(revocation_keys_path),
                "revocation_signature_required": True,
            },
        )
    finally:
        dispatcher.unregister(token)

    assert context.license_validation.revocation_status == "clear"
    assert context.license_validation.revocation_checked is True
    assert context.license_validation.revocation_generated_at is not None
    assert context.license_validation.revocation_signature_key == "rev-main"
    assert context.license_validation.revocation_reason is None
    assert context.license_validation.revocation_revoked_at is None
    assert any(event.severity in {AlertSeverity.INFO, AlertSeverity.WARNING} for event in events)


def test_bootstrap_environment_requires_keys_for_signed_revocations(
    tmp_path: Path, monkeypatch
) -> None:
    revocation_path = _write_revocations(
        tmp_path,
        revoked=[],
        generated_at="2024-07-01T12:00:00Z",
        sign=True,
    )
    dispatcher = get_alert_dispatcher()
    captured: list = []
    token = dispatcher.register(lambda event: captured.append(event))
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(
                tmp_path,
                monkeypatch=monkeypatch,
                license_settings={
                    "revocation_list_path": str(revocation_path),
                    "revocation_required": True,
                    "revocation_list_max_age_hours": 43800,
                    "revocation_signature_required": True,
                },
            )
    finally:
        dispatcher.unregister(token)

    assert captured
    assert any("revocation_keys_path" in str(event) for event in captured)


def test_bootstrap_environment_rejects_disallowed_profile(tmp_path: Path, monkeypatch) -> None:
    def _change_profile(path: Path) -> None:
        document = json.loads(path.read_text(encoding="utf-8"))
        payload = document["payload"]
        payload["profile"] = "vip"
        document["signature"] = build_hmac_signature(
            payload,
            key=LICENSE_KEY,
            algorithm="HMAC-SHA384",
            key_id="lic-1",
        )
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    dispatcher = get_alert_dispatcher()
    captured: list = []
    token = dispatcher.register(lambda event: captured.append(event))
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(
                tmp_path,
                mutate_license=_change_profile,
                monkeypatch=monkeypatch,
                license_settings={"allowed_profiles": ["paper"]},
            )
    finally:
        dispatcher.unregister(token)

    assert captured
    assert any(
        any("Profil licencji" in err for err in (event.context or {}).get("errors", []))
        for event in captured
    )


@pytest.fixture
def offline_signing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SigningKey]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DUDZIAN_SECURITY_SKIP", raising=False)
    monkeypatch.setattr(
        "bot_core.security.guards.collect_security_signals",
        lambda **_kwargs: SecuritySignals({}, ()),
    )
    monkeypatch.setattr("bot_core.security.hwid.HwIdProvider.read", lambda self: "abcd")
    monkeypatch.setattr("bot_core.security.fingerprint.get_local_fingerprint", lambda: "abcd")
    monkeypatch.setattr("bot_core.security.fingerprint._load_secret_from_keyring", lambda: None)
    monkeypatch.setattr("bot_core.security.fingerprint._store_secret_in_keyring", lambda _: False)
    signing_key = SigningKey.generate()
    monkeypatch.setenv(OFFLINE_PATH_ENV, str(tmp_path / "offline.lic"))
    monkeypatch.setenv(OFFLINE_KEY_ENV, signing_key.verify_key.encode().hex())
    yield signing_key
    reset_capability_guard()


def _write_signed_offline_license(
    path: Path,
    signing_key: SigningKey,
    *,
    sequence: int = 1,
    exchange_allowed: bool = True,
    extra_fields: Mapping[str, object] | None = None,
) -> None:
    payload = json.dumps(
        {
            "license_id": "fixture-offline-license",
            "hwid": "abcd",
            "sequence": sequence,
            "environments": ["paper"],
            "exchanges": {"stub": exchange_allowed},
            "modules": {"observability_ui": True},
            **(extra_fields or {}),
        }
    ).encode("utf-8")
    envelope = {
        "payload_b64": base64.b64encode(payload).decode("ascii"),
        "signature_b64": base64.b64encode(signing_key.sign(payload).signature).decode("ascii"),
    }
    path.write_text(json.dumps(envelope), encoding="utf-8")


def _block_protected_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_runtime_init(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Bootstrap reached protected runtime initialization")

    monkeypatch.setattr("bot_core.runtime.bootstrap.FileRiskRepository", unexpected_runtime_init)
    monkeypatch.setattr(SecretManager, "load_exchange_credentials", unexpected_runtime_init)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({OFFLINE_PATH_ENV: None}, id="key-only"),
        pytest.param({OFFLINE_KEY_ENV: None}, id="path-only"),
        pytest.param({OFFLINE_PATH_ENV: ""}, id="empty-path"),
        pytest.param({OFFLINE_KEY_ENV: ""}, id="empty-key"),
        pytest.param({OFFLINE_PATH_ENV: " \t"}, id="blank-path"),
        pytest.param({OFFLINE_KEY_ENV: " \t"}, id="blank-key"),
        pytest.param({OFFLINE_PATH_ENV: "", OFFLINE_KEY_ENV: ""}, id="both-empty"),
        pytest.param({OFFLINE_KEY_ENV: "not-hex"}, id="invalid-key-encoding"),
        pytest.param({OFFLINE_KEY_ENV: "aa"}, id="invalid-key-length"),
    ],
)
def test_bootstrap_rejects_invalid_offline_license_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_signing_key: SigningKey,
    overrides: Mapping[str, str | None],
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    _block_protected_runtime(monkeypatch)
    for name, value in overrides.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError):
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert get_capability_guard() is None


@pytest.mark.parametrize(
    "failure", ["missing-file", "wrong-signature", "invalid-json", "expired-trial", "wrong-hwid"]
)
def test_bootstrap_rejects_unusable_offline_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey, failure: str
) -> None:
    license_path = tmp_path / "offline.lic"
    if failure == "wrong-signature":
        _write_signed_offline_license(license_path, SigningKey.generate())
    elif failure == "invalid-json":
        license_path.write_text("{", encoding="utf-8")
    elif failure == "expired-trial":
        _write_signed_offline_license(
            license_path,
            offline_signing_key,
            extra_fields={"trial": {"enabled": True, "expires_at": "2001-01-01"}},
        )
    elif failure == "wrong-hwid":
        _write_signed_offline_license(
            license_path, offline_signing_key, extra_fields={"hwid": "different-fixture"}
        )
    _block_protected_runtime(monkeypatch)

    with pytest.raises(RuntimeError):
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert get_capability_guard() is None


@pytest.mark.parametrize("offline_overlay", [True, False], ids=["protected", "oem-only"])
def test_bootstrap_preserves_explicit_standalone_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_signing_key: SigningKey,
    offline_overlay: bool,
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    if not offline_overlay:
        monkeypatch.delenv(OFFLINE_PATH_ENV)
        monkeypatch.delenv(OFFLINE_KEY_ENV)
    standalone_guard = install_capability_guard(
        build_capabilities_from_payload({}, effective_date=date.today())
    )

    context = _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert (context.capability_guard is not None) is offline_overlay
    assert context.capability_guard is not standalone_guard
    assert get_capability_guard() is standalone_guard


@pytest.mark.parametrize("overlap", ["success", "metrics-denied", "cancelled"])
def test_overlapping_bootstraps_use_own_verified_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_signing_key: SigningKey,
    overlap: str,
) -> None:
    license_path = tmp_path / "offline.lic"
    _write_signed_offline_license(license_path, offline_signing_key)
    initial_cfg = _write_core_config(
        tmp_path, license_paths=_build_signed_license(tmp_path), metrics_enabled=True
    )
    pending_path = tmp_path / "pending"
    other_path = tmp_path / "other"
    pending_path.mkdir()
    other_path.mkdir()
    pending_cfg = _write_core_config(
        pending_path, license_paths=_build_signed_license(pending_path), metrics_enabled=True
    )
    other_cfg = _write_core_config(
        other_path,
        license_paths=_build_signed_license(other_path),
        metrics_enabled=overlap in {"metrics-denied", "cancelled"},
    )
    pending_at_repository = Event()
    resume_pending = Event()
    repository_cls = runtime_bootstrap.FileRiskRepository

    def controlled_repository(path: Path):
        if path.is_relative_to(pending_path):
            pending_at_repository.set()
            assert resume_pending.wait(15)
        return repository_cls(path)

    class LocalMetrics:
        def __init__(self) -> None:
            self.running = False

        def start(self) -> None:
            self.running = True

        def stop(self) -> None:
            self.running = False

    constructed_metrics: list[LocalMetrics] = []

    def metrics_factory(*_args: object, **_kwargs: object) -> LocalMetrics:
        server = LocalMetrics()
        constructed_metrics.append(server)
        return server

    context_cls = runtime_bootstrap.BootstrapContext

    def publish_context(**kwargs):
        if overlap == "cancelled" and len(constructed_metrics) == 2:
            server = kwargs.get("metrics_server")
            if server is constructed_metrics[1]:
                raise asyncio.CancelledError
        return context_cls(**kwargs)

    def start(config_path: Path):
        return bootstrap_environment(
            "paper_stub",
            config_path=config_path,
            secret_manager=_secret_manager_with_credentials(),
            adapter_factories={
                "stub": lambda credentials, **_kwargs: StubExchangeAdapter(credentials)
            },
        )

    monkeypatch.setattr(runtime_bootstrap, "FileRiskRepository", controlled_repository)
    monkeypatch.setattr(runtime_bootstrap, "build_metrics_server_from_config", metrics_factory)
    monkeypatch.setattr(runtime_bootstrap, "BootstrapContext", publish_context)
    initial = start(initial_cfg)
    initial_server = constructed_metrics[0]
    assert initial.metrics_server is initial_server
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(start, pending_cfg)
        try:
            assert pending_at_repository.wait(15)
            _write_signed_offline_license(
                license_path,
                offline_signing_key,
                sequence=2,
                extra_fields={"modules": {"observability_ui": overlap == "cancelled"}},
            )
            if overlap == "success":
                other = start(other_cfg)
                with pytest.raises(LicenseCapabilityError, match="Observability UI"):
                    runtime_bootstrap.UiTelemetryAlertSink(
                        other.alert_router, capability_guard=other.capability_guard
                    )
                assert constructed_metrics == [initial_server]
            elif overlap == "metrics-denied":
                with pytest.raises(LicenseCapabilityError, match="Observability UI"):
                    start(other_cfg)
                assert constructed_metrics == [initial_server]
            else:
                with pytest.raises(asyncio.CancelledError):
                    start(other_cfg)
                assert not constructed_metrics[1].running

            assert initial_server.running

            runtime_bootstrap.UiTelemetryAlertSink(
                initial.alert_router, capability_guard=initial.capability_guard
            )
        finally:
            resume_pending.set()
        admitted = pending.result(timeout=15)

    assert admitted.capability_guard is not initial.capability_guard
    assert admitted.metrics_server is constructed_metrics[-1]
    assert admitted.metrics_server.running
    admitted.close()
    assert not admitted.metrics_server.running
    assert initial_server.running
    initial.close()
    assert not initial_server.running


def test_bootstrap_refuses_offline_license_verifier_failure_without_logging_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_signing_key: SigningKey,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    _block_protected_runtime(monkeypatch)
    detail = "synthetic-private-verifier-detail"

    def broken_verifier(*_args: object, **_kwargs: object) -> None:
        raise OSError(detail)

    monkeypatch.setattr(LicenseService, "load_from_file", broken_verifier)

    with pytest.raises(RuntimeError) as captured:
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert detail not in str(captured.value)
    assert detail not in caplog.text
    assert get_capability_guard() is None


@pytest.mark.parametrize("failure", ["missing", "invalid-type", "different-capabilities", "raises"])
def test_bootstrap_refuses_incomplete_offline_license_guard_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey, failure: str
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    _block_protected_runtime(monkeypatch)

    def incomplete_build(capabilities: LicenseCapabilities) -> object:
        if failure == "missing":
            return None
        if failure == "invalid-type":
            return capabilities
        if failure == "different-capabilities":
            return CapabilityGuard(replace(capabilities, exchanges={"stub": False}))
        raise OSError("synthetic guard construction failure")

    monkeypatch.setattr("bot_core.runtime.bootstrap.build_capability_guard", incomplete_build)

    with pytest.raises(RuntimeError):
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert get_capability_guard() is None


def test_bootstrap_preserves_existing_context_after_early_config_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    initial = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    assert initial.capability_guard is not None
    initial_guard = initial.capability_guard
    invalid_config = tmp_path / "invalid.yaml"
    invalid_config.write_text("environments: [", encoding="utf-8")

    with monkeypatch.context() as denied_attempt:
        _block_protected_runtime(denied_attempt)
        with pytest.raises(yaml.YAMLError):
            bootstrap_environment(
                "paper_stub",
                config_path=invalid_config,
                secret_manager=_secret_manager_with_credentials(),
            )

    assert get_capability_guard() is None
    assert initial.capability_guard is initial_guard
    initial_guard.require_exchange("stub")
    monkeypatch.delenv(OFFLINE_PATH_ENV)
    monkeypatch.delenv(OFFLINE_KEY_ENV)
    retry = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    assert retry.license_validation.is_valid
    assert retry.capability_guard is None
    assert retry.license_capabilities is None
    assert get_capability_guard() is None


def test_bootstrap_offline_license_does_not_bypass_configured_oem_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    _block_protected_runtime(monkeypatch)
    dispatcher = get_alert_dispatcher()
    diagnostics: list = []
    token = dispatcher.register(diagnostics.append)
    try:
        with pytest.raises(RuntimeError):
            _bootstrap(tmp_path, mutate_license=_corrupt_oem_signature, monkeypatch=monkeypatch)
    finally:
        dispatcher.unregister(token)

    assert any(event.severity == AlertSeverity.CRITICAL for event in diagnostics)
    assert get_capability_guard() is None


def test_bootstrap_preserves_permitted_oem_warning_with_verified_offline_license_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    context = _bootstrap(
        tmp_path,
        monkeypatch=monkeypatch,
        license_settings={"revocation_list_path": str(tmp_path / "optional-revocations.json")},
    )

    assert context.license_validation.is_valid
    assert any(
        warning.code == "license.revocation.file_missing"
        for warning in context.license_validation.warnings
    )
    assert context.capability_guard is not None
    assert get_capability_guard() is None
    assert context.capability_guard is context.license_validation.capability_guard
    assert context.capability_guard.capabilities is context.license_capabilities
    assert (tmp_path / "logs/security_admin.log").is_file()


def test_bootstrap_aborts_on_offline_license_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey
) -> None:
    license_path = tmp_path / "offline.lic"
    _write_signed_offline_license(license_path, offline_signing_key, sequence=2)
    initial = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    assert initial.license_validation.is_valid
    assert initial.capability_guard is not None
    assert get_capability_guard() is None
    status_path = tmp_path / "var/security/license_status.json"
    accepted_status = status_path.read_bytes()

    _write_signed_offline_license(license_path, offline_signing_key, sequence=1)
    _block_protected_runtime(monkeypatch)
    with pytest.raises(LicenseRollbackDetectedError, match="rollback"):
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert status_path.read_bytes() == accepted_status
    assert get_capability_guard() is None


def test_bootstrap_enforces_exchange_capabilities_from_verified_offline_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey
) -> None:
    _write_signed_offline_license(
        tmp_path / "offline.lic", offline_signing_key, sequence=1, exchange_allowed=False
    )

    with pytest.raises(LicenseCapabilityError) as captured:
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert captured.value.capability == "stub"
    assert get_capability_guard() is None


@pytest.mark.parametrize("failure", ["trial-date", "status"])
def test_bootstrap_refuses_unverifiable_offline_policy_before_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_signing_key: SigningKey, failure: str
) -> None:
    license_path = tmp_path / "offline.lic"
    _write_signed_offline_license(license_path, offline_signing_key)
    initial = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    assert initial.capability_guard is not None
    status_path = tmp_path / "var/security/license_status.json"
    error: type[RuntimeError]
    if failure == "trial-date":
        _write_signed_offline_license(
            license_path,
            offline_signing_key,
            sequence=2,
            extra_fields={"trial": {"enabled": True, "expires_at": None}},
        )
        error = LicenseBundleError
    else:
        status_path.write_text("[]", encoding="utf-8")
        error = LicenseStateTamperedError
    previous_status = status_path.read_bytes()
    _block_protected_runtime(monkeypatch)

    with pytest.raises(error):
        _bootstrap(tmp_path, monkeypatch=monkeypatch)

    assert status_path.read_bytes() == previous_status
    initial.capability_guard.require_exchange("stub")


def test_offline_license_audit_remains_available_with_partial_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_signing_key: SigningKey,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_signed_offline_license(tmp_path / "offline.lic", offline_signing_key)
    initial = _bootstrap(tmp_path, monkeypatch=monkeypatch)
    assert initial.capability_guard is not None
    assert get_capability_guard() is None
    monkeypatch.delenv(OFFLINE_KEY_ENV)
    _block_protected_runtime(monkeypatch)

    assert manage_license.main(["audit"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["license_id"] == "fixture-offline-license"
    assert get_capability_guard() is None
