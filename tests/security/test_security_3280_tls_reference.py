"""Loopback reference for TLS/mTLS in Metrics and Cloud authentication RPCs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address
import json
from pathlib import Path
import secrets
from typing import Protocol

import grpc
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from bot_core.cloud.config import CloudAllowedClientConfig, CloudSecurityConfig
from bot_core.cloud.security import CloudAuthServicer, CloudSecurityManager
from bot_core.generated import trading_pb2, trading_pb2_grpc
from bot_core.runtime.cloud_client import (
    LicenseIdentity,
    load_cloud_client_options,
    perform_cloud_handshake,
)
from bot_core.runtime.metrics_service import create_server


def _issue_certificate(
    subject_name: str,
    *,
    issuer_key: rsa.RSAPrivateKey | None = None,
    issuer: x509.Certificate | None = None,
    usage: x509.ObjectIdentifier | None = None,
    loopback_identity: bool = False,
    expired: bool = False,
) -> tuple[rsa.RSAPrivateKey, x509.Certificate]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject_name)])
    now = datetime.now(timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer.subject if issuer is not None else subject)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1) if expired else now - timedelta(minutes=1))
        .not_valid_after(now - timedelta(minutes=1) if expired else now + timedelta(hours=1))
        .add_extension(
            x509.BasicConstraints(ca=issuer is None, path_length=0 if issuer is None else None),
            critical=True,
        )
    )
    if usage is not None:
        builder = builder.add_extension(x509.ExtendedKeyUsage([usage]), critical=True)
    if loopback_identity:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(IPv4Address("127.0.0.1"))]),
            critical=False,
        )
    elif usage == ExtendedKeyUsageOID.SERVER_AUTH:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName("unrelated.invalid")]),
            critical=False,
        )
    signing_key = issuer_key if issuer_key is not None else private_key
    return private_key, builder.sign(signing_key, hashes.SHA256())


def _private_key_pem(key: rsa.RSAPrivateKey) -> bytes:
    pem: bytes = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return pem


def _cert_pem(cert: x509.Certificate) -> bytes:
    pem: bytes = cert.public_bytes(serialization.Encoding.PEM)
    return pem


@pytest.fixture(scope="module")
def local_pki() -> dict[str, bytes]:
    ca_key, ca = _issue_certificate("Ephemeral TLS reference CA")
    foreign_ca_key, foreign_ca = _issue_certificate("Independent TLS reference CA")
    entries = {"ca": _cert_pem(ca), "foreign_ca": _cert_pem(foreign_ca)}
    for label, issuer_key, issuer, usage, loopback_identity in (
        ("server", ca_key, ca, ExtendedKeyUsageOID.SERVER_AUTH, True),
        ("other_name", ca_key, ca, ExtendedKeyUsageOID.SERVER_AUTH, False),
        ("client", ca_key, ca, ExtendedKeyUsageOID.CLIENT_AUTH, False),
        ("foreign_client", foreign_ca_key, foreign_ca, ExtendedKeyUsageOID.CLIENT_AUTH, False),
    ):
        key, cert = _issue_certificate(
            label,
            issuer_key=issuer_key,
            issuer=issuer,
            usage=usage,
            loopback_identity=loopback_identity,
        )
        entries[f"{label}_key"] = _private_key_pem(key)
        entries[f"{label}_cert"] = _cert_pem(cert)
    return entries


_TLS_CASE_ARGS = ("mutual", "server_name", "client_ca", "client_identity", "accepted")
_TLS_CASES = (
    pytest.param(False, "server", "ca", None, True, id="tls-accepts-trusted-server"),
    pytest.param(False, "server", "foreign_ca", None, False, id="tls-refuses-untrusted-server-ca"),
    pytest.param(False, "other_name", "ca", None, False, id="tls-refuses-server-name-mismatch"),
    pytest.param(False, "server", None, None, False, id="tls-refuses-plaintext"),
    pytest.param(True, "server", "ca", "client", True, id="mtls-accepts-trusted-client"),
    pytest.param(True, "server", "ca", None, False, id="mtls-refuses-missing-client-cert"),
    pytest.param(
        True, "server", "ca", "foreign_client", False, id="mtls-refuses-untrusted-client-ca"
    ),
)


class _SnapshotWithNotes(Protocol):
    notes: str


@pytest.mark.parametrize(_TLS_CASE_ARGS, _TLS_CASES)
@pytest.mark.timeout(5)
def test_metrics_grpc_tls_reference(
    local_pki: dict[str, bytes],
    mutual: bool,
    server_name: str,
    client_ca: str | None,
    client_identity: str | None,
    accepted: bool,
) -> None:
    receipts: list[str] = []

    class CaptureSink:
        def handle_snapshot(self, snapshot: _SnapshotWithNotes) -> None:
            receipts.append(snapshot.notes)

    server = create_server(
        host="127.0.0.1",
        port=0,
        sinks=[CaptureSink()],
        enable_logging_sink=False,
        tls_config={
            "certificate": local_pki[f"{server_name}_cert"],
            "private_key": local_pki[f"{server_name}_key"],
            "client_ca": local_pki["ca"] if mutual else None,
            "require_client_auth": mutual,
        },
    )
    try:
        server.start()
        assert server.tls_enabled
        assert server.tls_client_auth_required == mutual
        if client_ca is None:
            channel = grpc.insecure_channel(server.address)
        else:
            credentials = grpc.ssl_channel_credentials(
                root_certificates=local_pki[client_ca],
                private_key=local_pki[f"{client_identity}_key"] if client_identity else None,
                certificate_chain=local_pki[f"{client_identity}_cert"] if client_identity else None,
            )
            channel = grpc.secure_channel(server.address, credentials)
        with channel:
            push = trading_pb2_grpc.MetricsServiceStub(channel).PushMetrics
            # Protobuf publishes message classes dynamically from its descriptors.
            snapshot_factory = getattr(trading_pb2, "MetricsSnapshot")
            snapshot = snapshot_factory(notes="TLS reference")
            if accepted:
                assert push(snapshot, timeout=2).accepted
                assert receipts == ["TLS reference"]
            else:
                with pytest.raises(grpc.RpcError) as error:
                    push(snapshot, timeout=2)
                assert error.value.code() == grpc.StatusCode.UNAVAILABLE
                assert receipts == []
    finally:
        server.stop(grace=0)


def _write_client_tls_fixture(
    directory: Path, local_pki: dict[str, bytes], client_ca: str | None, client_identity: str | None
) -> dict[str, str | bool]:
    if client_ca is None:
        return {"enabled": False}
    components = {"ca_certificate": client_ca}
    if client_identity:
        components["client_certificate"] = f"{client_identity}_cert"
        components["client_key"] = f"{client_identity}_key"
    tls: dict[str, str | bool] = {"enabled": True}
    for field, component in components.items():
        path = directory / f"{field}.pem"
        path.touch(mode=0o600, exist_ok=False)
        path.write_bytes(local_pki[component])
        tls[field] = path.name
    return tls


@pytest.mark.parametrize(_TLS_CASE_ARGS, _TLS_CASES)
@pytest.mark.timeout(5)
def test_cloud_auth_grpc_tls_reference(
    local_pki: dict[str, bytes],
    tmp_path: Path,
    mutual: bool,
    server_name: str,
    client_ca: str | None,
    client_identity: str | None,
    accepted: bool,
) -> None:
    secret = secrets.token_bytes(32)
    identity = LicenseIdentity(license_id="TLS-REFERENCE", fingerprint="TLS-REFERENCE-DEVICE")
    audit_path = tmp_path / "cloud-auth.jsonl"
    manager = CloudSecurityManager(
        CloudSecurityConfig(
            require_handshake=True,
            audit_log_path=audit_path,
            allowed_clients=(
                CloudAllowedClientConfig(
                    license_id=identity.license_id,
                    fingerprint=identity.fingerprint,
                    shared_secret=secret,
                ),
            ),
        )
    )
    handler_calls: list[None] = []

    def observe_application_call() -> dict[str, str]:
        handler_calls.append(None)
        return {}

    with ThreadPoolExecutor(max_workers=2) as workers:
        server = grpc.server(workers)
        servicer = CloudAuthServicer(manager, health_headers_provider=observe_application_call)
        trading_pb2_grpc.add_CloudAuthServiceServicer_to_server(servicer, server)
        credentials = grpc.ssl_server_credentials(
            ((local_pki[f"{server_name}_key"], local_pki[f"{server_name}_cert"]),),
            root_certificates=local_pki["ca"] if mutual else None,
            require_client_auth=mutual,
        )
        port = server.add_secure_port("127.0.0.1:0", credentials)
        assert port > 0
        config_path = tmp_path / "client.yaml"
        config_path.write_text(
            json.dumps(
                {
                    "address": f"127.0.0.1:{port}",
                    "tls": _write_client_tls_fixture(
                        tmp_path, local_pki, client_ca, client_identity
                    ),
                }
            ),
            encoding="utf-8",
        )
        server.start()
        try:
            options = load_cloud_client_options(config_path)
            result = perform_cloud_handshake(
                options, identity, metadata=(), license_secret=secret, secret_path=None, timeout=2
            )
            if accepted:
                assert result.status == "ok"
                assert result.session_token
                assert len(handler_calls) == 2
                events = [
                    json.loads(line)["event"]
                    for line in audit_path.read_text(encoding="utf-8").splitlines()
                ]
                assert events == ["cloud_auth_granted"]
            else:
                assert result.status == "error"
                assert result.session_token is None
                assert handler_calls == []
                assert not audit_path.exists()
        finally:
            assert server.stop(grace=0).wait(timeout=1)
