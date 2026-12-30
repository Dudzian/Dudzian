"""Composed cloud regressions against the public IssueChallenge wire contract."""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from bot_core.cloud import security
from bot_core.cloud.config import (
    CloudAllowedClientConfig,
    CloudConfigError,
    CloudLicenseConfig,
    CloudSecurityConfig,
    CloudServerConfig,
    load_cloud_server_config,
)
from bot_core.cloud.security import (
    CloudAuthorizationError,
    CloudSecurityError,
    CloudSecurityManager,
)
from bot_core.cloud.service import CloudRuntimeService
from bot_core.generated import trading_pb2 as pb
from bot_core.security.fingerprint import sign_license_payload
from bot_core.security.license_service import LicenseServiceError


@pytest.fixture
def clock(monkeypatch):
    state = {"elapsed": 1000.0, "wall": datetime(2026, 11, 22, tzinfo=timezone.utc)}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state["wall"]

    monkeypatch.setattr(security, "time", SimpleNamespace(monotonic=lambda: state["elapsed"]))
    monkeypatch.setattr(security, "datetime", Clock)
    return state


def _client(tmp_path, *, licensed=False, secret=b"synthetic-only"):
    return CloudAllowedClientConfig(
        "TEST-ONLY",
        "TEST-HWID",
        secret,
        license_bundle_path=tmp_path / "fixture.lic" if licensed else None,
    )


def _manager(tmp_path, *, client=None, service=None, ttl=60):
    return CloudSecurityManager(
        CloudSecurityConfig(
            require_handshake=True,
            session_ttl_seconds=ttl,
            audit_log_path=tmp_path / "audit.jsonl",
            allowed_clients=(client or _client(tmp_path),),
        ),
        license_service=service,
    )


def _challenge(manager):
    return manager.issue_challenge(
        pb.CloudChallengeRequest(license_id="TEST-ONLY", fingerprint="TEST-HWID")
    )


def _request(manager, *, nonce=None, secret=b"synthetic-only"):
    payload = {
        "license_id": "TEST-ONLY",
        "fingerprint": "TEST-HWID",
        "nonce": nonce or _challenge(manager),
    }
    signature = sign_license_payload(payload, fingerprint="TEST-HWID", secret=secret)
    return pb.CloudAuthRequest(**payload, signature=pb.CloudAuthSignature(**signature))


def _metadata(session):
    return (("authorization", f"CloudSession {session.token}"),)


def _snapshot(license_id="TEST-ONLY"):
    return SimpleNamespace(capabilities=SimpleNamespace(license_id=license_id))


def test_duplicate_client_refresh_keeps_existing_binding(tmp_path, clock):
    client = _client(tmp_path)
    manager = _manager(tmp_path, client=client)
    session = manager.authorize(_request(manager))
    other = _client(tmp_path, secret=b"second-synthetic-value")

    with pytest.raises(CloudSecurityError, match="tożsamoś"):
        manager.refresh_allowed_clients((client, other))

    assert manager.require_session(_metadata(session)) == session


def test_service_rejects_duplicate_client_config_before_context(tmp_path):
    def fail_if_built(**_kwargs):
        pytest.fail("Cloud context constructed before allowlist validation")

    config = CloudServerConfig(
        security=CloudSecurityConfig(
            require_handshake=True,
            allowed_clients=(_client(tmp_path), _client(tmp_path, licensed=True)),
        )
    )
    service = CloudRuntimeService(config, context_builder=fail_if_built)

    with pytest.raises(CloudConfigError, match="tożsamoś"):
        service.start()

    assert service.address is None
    assert service.context is None


@pytest.mark.parametrize("snapshot", [None, SimpleNamespace(), _snapshot(None), _snapshot("")])
def test_configured_license_requires_exact_identity(tmp_path, clock, snapshot):
    manager = _manager(
        tmp_path,
        client=_client(tmp_path, licensed=True),
        service=SimpleNamespace(load_from_file=lambda *args, **kwargs: snapshot),
    )
    with pytest.raises(CloudAuthorizationError):
        manager.authorize(_request(manager))


@pytest.mark.parametrize("failure", [FileNotFoundError, LicenseServiceError, RuntimeError])
def test_existing_session_revalidates_license_and_cannot_revive(tmp_path, clock, failure):
    class Service:
        valid = True

        def load_from_file(self, *args, **kwargs):
            if not self.valid:
                raise failure("synthetic license refusal")
            return _snapshot()

    service = Service()
    manager = _manager(tmp_path, client=_client(tmp_path, licensed=True), service=service)
    session = manager.authorize(_request(manager))
    service.valid = False
    with pytest.raises(CloudAuthorizationError):
        manager.require_session(_metadata(session))
    service.valid = True
    with pytest.raises(CloudAuthorizationError):
        manager.require_session(_metadata(session))


def test_blocking_license_verification_cannot_extend_monotonic_session_ttl(tmp_path, clock):
    class Service:
        calls = 0

        def load_from_file(self, *args, **kwargs):
            self.calls += 1
            if self.calls > 1:
                clock["elapsed"] += 61
                clock["wall"] -= timedelta(hours=1)
            return _snapshot()

    manager = _manager(tmp_path, client=_client(tmp_path, licensed=True), service=Service())
    session = manager.authorize(_request(manager))
    with pytest.raises(CloudAuthorizationError):
        manager.require_session(_metadata(session))
    assert session.token not in manager._sessions


@pytest.mark.parametrize("reading", [float("nan"), float("inf"), float("-inf"), 999.0])
def test_invalid_clock_cannot_admit_existing_session(tmp_path, clock, reading):
    manager = _manager(tmp_path)
    session = manager.authorize(_request(manager))
    clock["elapsed"] = reading
    with pytest.raises(CloudAuthorizationError):
        manager.require_session(_metadata(session))


@pytest.mark.parametrize("reading", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_clock_cannot_issue_challenge(tmp_path, clock, reading):
    manager = _manager(tmp_path)
    clock["elapsed"] = reading
    with pytest.raises(CloudAuthorizationError):
        _challenge(manager)


@pytest.mark.parametrize("operation", ["challenge", "proof", "session"])
def test_inherited_manager_refuses_after_pid_change(tmp_path, clock, monkeypatch, operation):
    manager = _manager(tmp_path)
    request = _request(manager)
    session = manager.authorize(_request(manager))
    monkeypatch.setattr(
        security, "os", SimpleNamespace(getpid=lambda: os.getpid() + 1), raising=False
    )
    with pytest.raises(CloudAuthorizationError):
        if operation == "challenge":
            _challenge(manager)
        elif operation == "proof":
            manager.authorize(request)
        else:
            manager.require_session(_metadata(session))


def test_mutable_original_secret_cannot_preserve_rotated_session(tmp_path, clock):
    client = _client(tmp_path, secret=bytearray(b"synthetic-only"))
    manager = _manager(tmp_path, client=client)
    session = manager.authorize(_request(manager))
    client.shared_secret[:] = b"rotated-synthetic"
    manager.refresh_allowed_clients((client,))
    with pytest.raises(CloudAuthorizationError):
        manager.require_session(_metadata(session))


def test_config_mutation_without_refresh_cannot_change_active_secret(tmp_path, clock):
    client = _client(tmp_path)
    manager = _manager(tmp_path, client=client)
    nonce = _challenge(manager)
    client.shared_secret = b"rotated-synthetic"
    with pytest.raises(CloudAuthorizationError):
        manager.authorize(_request(manager, nonce=nonce, secret=b"rotated-synthetic"))


@pytest.mark.parametrize("limit", ["MAX_CLOUD_SESSIONS", "MAX_CLIENT_CLOUD_SESSIONS"])
def test_session_capacity_refuses_before_verification(tmp_path, clock, monkeypatch, limit):
    monkeypatch.setattr(security, limit, 2, raising=False)
    manager = _manager(tmp_path)
    sessions = [manager.authorize(_request(manager)) for _ in range(2)]
    pending = _request(manager)
    calls = []
    actual = security.verify_license_payload_signature

    def verify(*args, **kwargs):
        calls.append(True)
        return actual(*args, **kwargs)

    monkeypatch.setattr(security, "verify_license_payload_signature", verify)
    with pytest.raises(CloudAuthorizationError):
        manager.authorize(pending)
    assert not calls
    for session in sessions:
        assert manager.require_session(_metadata(session)) == session


def test_pending_challenge_client_budget_is_bounded(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(security, "MAX_CLIENT_AUTH_CHALLENGES", 2, raising=False)
    manager = _manager(tmp_path)
    nonces = [_challenge(manager), _challenge(manager)]
    with pytest.raises(CloudAuthorizationError):
        _challenge(manager)
    manager.authorize(_request(manager, nonce=nonces[0]))


@pytest.mark.parametrize("failure", [FileNotFoundError, LicenseServiceError, RuntimeError])
def test_required_service_license_refuses_before_context(tmp_path, clock, failure):
    calls = []

    def load(*args, **kwargs):
        raise failure("synthetic required-license refusal")

    def build(**kwargs):
        calls.append(True)
        raise AssertionError("Required license must refuse before context construction")

    service = CloudRuntimeService(
        CloudServerConfig(
            host="127.0.0.1",
            license=CloudLicenseConfig(enabled=True, bundle_path=tmp_path / "fixture.lic"),
        ),
        context_builder=build,
        license_service=SimpleNamespace(load_from_file=load),
    )
    with pytest.raises(CloudSecurityError):
        service.start()
    assert not calls


def test_enabled_service_license_requires_bundle(tmp_path, clock):
    calls = []
    service = CloudRuntimeService(
        CloudServerConfig(host="127.0.0.1", license=CloudLicenseConfig(enabled=True)),
        context_builder=lambda **kwargs: calls.append(True),
    )
    with pytest.raises(CloudSecurityError):
        service.start()
    assert not calls


@pytest.mark.parametrize("snapshot", [None, SimpleNamespace(), _snapshot(None), _snapshot("")])
def test_required_service_license_rejects_unbound_snapshot_before_context(tmp_path, snapshot):
    calls = []
    service = CloudRuntimeService(
        CloudServerConfig(
            license=CloudLicenseConfig(enabled=True, bundle_path=tmp_path / "fixture.lic")
        ),
        context_builder=lambda **kwargs: calls.append(True),
        license_service=SimpleNamespace(load_from_file=lambda *args, **kwargs: snapshot),
    )
    with pytest.raises(CloudSecurityError):
        service.start()
    assert not calls
    assert not service._starting


def test_stop_during_required_license_verification_cancels_start_before_context(tmp_path):
    blocked, release = Event(), Event()
    calls = []

    def load(*args, **kwargs):
        blocked.set()
        assert release.wait(5)
        return _snapshot()

    service = CloudRuntimeService(
        CloudServerConfig(
            license=CloudLicenseConfig(enabled=True, bundle_path=tmp_path / "fixture.lic")
        ),
        context_builder=lambda **kwargs: calls.append(True),
        license_service=SimpleNamespace(load_from_file=load),
    )
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(service.start)
        try:
            assert blocked.wait(5)
            service.stop()
        finally:
            release.set()
        pending.result(timeout=5)
    assert not calls
    assert not service._starting
    assert service.address is None


@pytest.mark.parametrize("value", [-1, -0.1, float("nan"), float("inf"), float("-inf")])
def test_loader_and_manager_reject_invalid_session_ttl(tmp_path, value):
    import yaml

    config = tmp_path / "cloud.yaml"
    config.write_text(
        yaml.safe_dump({"security": {"session_ttl_seconds": value}}), encoding="utf-8"
    )
    with pytest.raises(CloudConfigError):
        load_cloud_server_config(config)
    with pytest.raises(CloudSecurityError):
        _manager(tmp_path, ttl=value)


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 900), (False, 900), (0, 900), (0.1, 60), (120, 120)]
)
def test_loader_and_manager_share_existing_session_ttl_normalization(tmp_path, value, expected):
    import yaml

    config = tmp_path / "cloud.yaml"
    config.write_text(
        yaml.safe_dump({"security": {"session_ttl_seconds": value}}), encoding="utf-8"
    )
    assert load_cloud_server_config(config).security.session_ttl_seconds == expected
    assert _manager(tmp_path, ttl=value)._session_ttl == expected


@pytest.mark.parametrize("fault", ["expired_challenge", "invalidation"])
def test_session_publication_rechecks_challenge_and_lifecycle_after_token_mint(
    tmp_path, clock, monkeypatch, fault
):
    manager = _manager(tmp_path, ttl=900)
    request = _request(manager)

    def mint(_bytes):
        if fault == "expired_challenge":
            clock["elapsed"] += 61
        else:
            manager.invalidate_sessions()
        return "synthetic-session-token"

    monkeypatch.setattr(security, "secrets", SimpleNamespace(token_urlsafe=mint))
    with pytest.raises(CloudAuthorizationError):
        manager.authorize(request)
    assert not manager._sessions


def test_clock_fault_during_reentrant_license_verification_invalidates_inflight_proof(
    tmp_path, clock
):
    class Service:
        def load_from_file(self, *args, **kwargs):
            clock["elapsed"] = float("nan")
            with pytest.raises(CloudAuthorizationError):
                _challenge(manager)
            clock["elapsed"] = 1001.0
            return _snapshot()

    manager = _manager(tmp_path, client=_client(tmp_path, licensed=True), service=Service())
    with pytest.raises(CloudAuthorizationError):
        manager.authorize(_request(manager))
    assert not manager._sessions


def test_concurrent_authorization_cannot_exceed_client_capacity(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(security, "MAX_CLIENT_CLOUD_SESSIONS", 2)
    manager = _manager(tmp_path)
    existing = manager.authorize(_request(manager))
    requests = [_request(manager), _request(manager)]
    start = Barrier(2)

    def authorize(request):
        start.wait(timeout=5)
        try:
            return manager.authorize(request)
        except CloudAuthorizationError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(authorize, requests))
    assert sum(result is not None for result in results) == 1
    assert len(manager._sessions) == 2
    assert manager.require_session(_metadata(existing)) is existing
