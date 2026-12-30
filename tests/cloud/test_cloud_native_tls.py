"""Production Cloud CLI transport tests with a synthetic loopback PKI."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
from typing import Literal
from unittest.mock import patch

import grpc
import pytest
import yaml
from cryptography.x509.oid import ExtendedKeyUsageOID
from google.protobuf.empty_pb2 import Empty
from nacl.signing import SigningKey

from bot_core.generated import trading_pb2_grpc
from bot_core.runtime.cloud_client import (
    LicenseIdentity,
    load_cloud_client_options,
    perform_cloud_handshake,
)
from bot_core.security import guards
from bot_core.security.fingerprint import DeviceFingerprintGenerator
from bot_core.security.signing import build_hmac_signature, canonical_json_bytes
from tests.security.test_security_fingerprint import _collect_signals
from tests.security.test_security_3280_tls_reference import (
    _cert_pem,
    _issue_certificate,
    _private_key_pem,
)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_trading_stubs,
    pytest.mark.skipif(os.name != "posix", reason="Native TLS key permissions require POSIX"),
]

_REPO = Path(__file__).resolve().parents[2]
_CLI_ARGS = ("--config", "cloud.yaml", "--ready-file", "ready.json", "--health-file", "health.json")


@pytest.fixture(scope="module")
def native_pki() -> dict[str, bytes]:
    ca_key, ca = _issue_certificate("Native test CA")
    foreign_key, foreign_ca = _issue_certificate("Foreign test CA")
    pem = {"ca": _cert_pem(ca), "foreign_ca": _cert_pem(foreign_ca)}
    entries = (
        ("server", ca_key, ca, ExtendedKeyUsageOID.SERVER_AUTH, True, False),
        ("other_name", ca_key, ca, ExtendedKeyUsageOID.SERVER_AUTH, False, False),
        ("expired_server", ca_key, ca, ExtendedKeyUsageOID.SERVER_AUTH, True, True),
        ("client", ca_key, ca, ExtendedKeyUsageOID.CLIENT_AUTH, False, False),
        ("expired_client", ca_key, ca, ExtendedKeyUsageOID.CLIENT_AUTH, False, True),
        ("foreign_client", foreign_key, foreign_ca, ExtendedKeyUsageOID.CLIENT_AUTH, False, False),
    )
    for label, issuer_key, issuer, usage, loopback, expired in entries:
        key, certificate = _issue_certificate(
            label,
            issuer_key=issuer_key,
            issuer=issuer,
            usage=usage,
            loopback_identity=loopback,
            expired=expired,
        )
        pem[label] = _cert_pem(certificate)
        pem[f"{label}_key"] = _private_key_pem(key)
    return pem


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.write_bytes(canonical_json_bytes(data))


def _prepare_server(
    directory: Path,
    pki: dict[str, bytes],
    *,
    mutual: bool,
    server_identity: str = "server",
    license_allows_exchange: bool = True,
) -> tuple[dict[str, str], bytes, LicenseIdentity]:
    for name, data in pki.items():
        path = directory / f"{name}.pem"
        path.touch(mode=0o600, exist_ok=False)
        path.write_bytes(data)

    flag_key = secrets.token_bytes(32)
    client_secret = secrets.token_bytes(32)
    now = int(time.time())
    flag: dict[str, object] = {
        "enabled": True,
        "issued_at": now,
        "expires_at": now + 3600,
        "version": 1,
    }
    _write_json(directory / "flag.json", flag)
    _write_json(directory / "flag.sig", build_hmac_signature(flag, key=flag_key))

    runtime: dict[str, object] = yaml.safe_load(
        (_REPO / "config" / "runtime.yaml").read_text(encoding="utf-8")
    )
    trading = runtime["trading"]
    assert isinstance(trading, dict)
    assert trading["enable_live_mode"] is False
    assert trading["enable_paper_mode"] is True
    runtime["core"] = {"path": str(_REPO / "config" / "core.yaml")}
    runtime["cloud"] = {
        "enabled": False,
        "enabled_signed": {
            "flag_path": "flag.json",
            "signature_path": "flag.sig",
            "algorithm": "HMAC-SHA256",
            "key_env": "CLOUD_RUNTIME_FLAG_SECRET",
        },
    }
    _write_json(directory / "runtime.yaml", runtime)

    hardware_fixture = {
        "OEM_CPU_ID": "native-cloud-cpu",
        "OEM_MAC_ADDRESSES": "02:00:00:00:00:01",
        "OEM_HOSTNAME": "native-cloud-fixture",
        "OEM_TPM_ID": "native-cloud-tpm",
        "OEM_DONGLE_ID": "native-cloud-dongle",
    }
    identity = LicenseIdentity(
        license_id="NATIVE-TLS-FIXTURE",
        fingerprint=DeviceFingerprintGenerator(env=hardware_fixture).generate_fingerprint(),
    )
    signing_key = SigningKey.generate()
    license_payload: bytes = canonical_json_bytes(
        {
            "license_id": identity.license_id,
            "hwid": identity.fingerprint,
            "environments": ["paper"],
            "exchanges": {"binance_spot": license_allows_exchange},
            "strategies": {"trend_d1": True},
        }
    )
    license_path = directory / "license.json"
    _write_json(
        license_path,
        {
            "payload_b64": base64.b64encode(license_payload).decode("ascii"),
            "signature_b64": base64.b64encode(signing_key.sign(license_payload).signature).decode(
                "ascii"
            ),
        },
    )

    tls: dict[str, object] = {
        "enabled": True,
        "certificate_path": f"{server_identity}.pem",
        "private_key_path": f"{server_identity}_key.pem",
        "require_client_auth": mutual,
    }
    if mutual:
        tls["client_ca_path"] = "ca.pem"
    _write_json(
        directory / "cloud.yaml",
        {
            "host": "127.0.0.1",
            "port": 0,
            "runtime": {"config_path": "runtime.yaml", "entrypoint": "trading_gui"},
            "marketplace": {"auto_reload": False},
            "license": {
                "enabled": True,
                "bundle_path": license_path.name,
                "expected_hwid": identity.fingerprint,
            },
            "security": {
                "require_handshake": True,
                "audit_log_path": str(directory / "cloud-auth.jsonl"),
                "allowed_clients": [
                    {
                        "license_id": identity.license_id,
                        "fingerprint": identity.fingerprint,
                        "shared_secret_env": "NATIVE_CLOUD_FIXTURE_CLIENT_CREDENTIAL",
                        "license_bundle_path": license_path.name,
                    }
                ],
            },
            "tls": tls,
        },
    )
    inherited = ("PATH", "LANG", "COVERAGE_PROCESS_CONFIG")
    env = {key: os.environ[key] for key in inherited if key in os.environ}
    env.update(
        {
            **hardware_fixture,
            "CLOUD_RUNTIME_FLAG_SECRET": "base64:" + base64.b64encode(flag_key).decode("ascii"),
            "NATIVE_CLOUD_FIXTURE_CLIENT_CREDENTIAL": "base64:"
            + base64.b64encode(client_secret).decode("ascii"),
            "BOT_CORE_LICENSE_PATH": str(license_path),
            "BOT_CORE_LICENSE_PUBLIC_KEY": signing_key.verify_key.encode().hex(),
            "PYTHONPATH": str(_REPO),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CI": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    return env, client_secret, identity


def _run_cloud_fixture_cli(*, ineligible_host: bool) -> int:
    from scripts import run_cloud_service

    observations = (
        _collect_signals(cpu_flags=("hypervisor",), systemd_virtualization="kvm")
        if ineligible_host
        else _collect_signals()
    )
    # Model the host's measurements while using the real licensing policy and gRPC transport.
    with patch.object(guards, "collect_security_signals", return_value=observations):
        return run_cloud_service.main(_CLI_ARGS)


def _command(*, modeled_host: Literal["eligible", "ineligible"] | None = None) -> list[str]:
    if modeled_host is None:
        return [sys.executable, str(_REPO / "scripts" / "run_cloud_service.py"), *_CLI_ARGS]
    return [
        sys.executable,
        "-c",
        "from tests.cloud.test_cloud_native_tls import _run_cloud_fixture_cli; "
        f"raise SystemExit(_run_cloud_fixture_cli(ineligible_host={modeled_host == 'ineligible'}))",
    ]


def _wait_for_ready(process: subprocess.Popen[bytes], directory: Path) -> str:
    ready_path = directory / "ready.json"
    deadline = time.monotonic() + 20
    while process.poll() is None and time.monotonic() < deadline:
        if ready_path.exists():
            ready: dict[str, object] = json.loads(ready_path.read_bytes())
            if ready.get("healthStatus") == "ready" and ready.get("orchestratorReady") is True:
                address = ready.get("address")
                assert isinstance(address, str) and address.startswith("127.0.0.1:")
                return address
        time.sleep(0.05)
    raise AssertionError(f"Cloud CLI did not become ready. Exit status: {process.poll()}")


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        assert process.wait(timeout=6) == 0
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)
        raise


def _client_config(directory: Path, address: str, ca: str | None, identity: str | None) -> Path:
    tls: dict[str, object] = {"enabled": ca is not None}
    if ca is not None:
        tls["ca_certificate"] = f"{ca}.pem"
    if identity is not None:
        tls["client_certificate"] = f"{identity}.pem"
        tls["client_key"] = f"{identity}_key.pem"
    path = directory / "client.yaml"
    _write_json(path, {"address": address, "tls": tls})
    return path


@pytest.mark.parametrize("mutual", (False, True), ids=("tls", "mtls"))
@pytest.mark.timeout(30)
def test_native_cloud_cli_secure_client_authorization(
    tmp_path: Path, native_pki: dict[str, bytes], mutual: bool
) -> None:
    env, client_secret, identity = _prepare_server(tmp_path, native_pki, mutual=mutual)
    client = "client" if mutual else None
    with (tmp_path / "process.log").open("wb") as log:
        process = subprocess.Popen(
            _command(modeled_host="eligible"),
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            address = _wait_for_ready(process, tmp_path)
            options = load_cloud_client_options(_client_config(tmp_path, address, "ca", client))
            first, second = (
                perform_cloud_handshake(
                    options, identity, license_secret=client_secret, secret_path=None, timeout=2
                )
                for _ in range(2)
            )
            assert first.status == second.status == "ok"
            assert first.session_token and second.session_token
            assert first.session_token != second.session_token
            assert options.tls_credentials is not None
            metadata = (("authorization", f"CloudSession {first.session_token}"),)
            with grpc.secure_channel(address, options.tls_credentials) as channel:
                check = trading_pb2_grpc.HealthServiceStub(channel).Check
                with pytest.raises(grpc.RpcError) as missing_session:
                    check(Empty(), timeout=2)
                assert missing_session.value.code() == grpc.StatusCode.UNAUTHENTICATED
                assert check(Empty(), metadata=metadata, timeout=2).version

                failures: list[tuple[str | None, str | None]] = [
                    (None, None),
                    ("foreign_ca", client),
                ]
                if mutual:
                    failures.extend(
                        (
                            ("ca", None),
                            ("ca", "foreign_client"),
                            ("ca", "expired_client"),
                            ("ca", "server"),
                        )
                    )
                for ca, rejected_client in failures:
                    rejected_options = load_cloud_client_options(
                        _client_config(tmp_path, address, ca, rejected_client)
                    )
                    refusal = perform_cloud_handshake(
                        rejected_options,
                        identity,
                        license_secret=client_secret,
                        secret_path=None,
                        timeout=2,
                    )
                    assert refusal.status == "error"
                    assert refusal.session_token is None

                # The running server checks the configured license again before permitting RPCs.
                (tmp_path / "license.json").unlink()
                with pytest.raises(grpc.RpcError) as withdrawn:
                    check(Empty(), metadata=metadata, timeout=2)
                assert withdrawn.value.code() == grpc.StatusCode.UNAUTHENTICATED

            events = [
                json.loads(line)["event"]
                for line in (tmp_path / "cloud-auth.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            assert events.count("cloud_auth_granted") == 2
        finally:
            _stop(process)

    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", int(address.rsplit(":", 1)[1])), timeout=1)


@pytest.mark.timeout(30)
def test_native_cloud_cli_client_rejects_unrelated_server_identity(
    tmp_path: Path, native_pki: dict[str, bytes]
) -> None:
    env, client_secret, identity = _prepare_server(
        tmp_path, native_pki, mutual=False, server_identity="other_name"
    )
    with (tmp_path / "process.log").open("wb") as log:
        process = subprocess.Popen(
            _command(modeled_host="eligible"),
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            address = _wait_for_ready(process, tmp_path)
            options = load_cloud_client_options(_client_config(tmp_path, address, "ca", None))
            refusal = perform_cloud_handshake(
                options, identity, license_secret=client_secret, secret_path=None, timeout=2
            )
            assert refusal.status == "error"
            assert refusal.session_token is None
            assert not (tmp_path / "cloud-auth.jsonl").exists()
        finally:
            _stop(process)


@pytest.mark.parametrize("fault", ("expired", "permissions", "mismatch", "malformed", "symlink"))
@pytest.mark.timeout(30)
def test_native_cloud_cli_refuses_invalid_server_credentials(
    tmp_path: Path, native_pki: dict[str, bytes], fault: str
) -> None:
    server_identity = "expired_server" if fault == "expired" else "server"
    env, _, _ = _prepare_server(tmp_path, native_pki, mutual=False, server_identity=server_identity)
    key = tmp_path / f"{server_identity}_key.pem"
    if fault == "permissions":
        key.chmod(0o644)
    elif fault == "mismatch":
        key.write_bytes(native_pki["client_key"])
    elif fault == "malformed":
        (tmp_path / "server.pem").write_text("invalid certificate", encoding="utf-8")
    elif fault == "symlink":
        target = key.with_name("genuine_key.pem")
        key.rename(target)
        key.symlink_to(target)
    _assert_cloud_start_refused(tmp_path, env, _command())


@pytest.mark.parametrize(
    "missing", ("BOT_CORE_LICENSE_PATH", "BOT_CORE_LICENSE_PUBLIC_KEY"), ids=("path", "public-key")
)
@pytest.mark.timeout(30)
def test_native_cloud_cli_refuses_partial_offline_license(
    tmp_path: Path, native_pki: dict[str, bytes], missing: str
) -> None:
    env, _, _ = _prepare_server(tmp_path, native_pki, mutual=True)
    del env[missing]
    _assert_cloud_start_refused(tmp_path, env, _command())
    # On key-only input the Cloud-specific license check succeeds before bootstrap refuses.
    status_path = tmp_path / "var" / "security" / "license_status.json"
    assert status_path.is_file() == (missing == "BOT_CORE_LICENSE_PATH")


@pytest.mark.parametrize("fault", ("ineligible-host", "unlicensed-exchange"))
@pytest.mark.timeout(30)
def test_native_cloud_cli_enforces_offline_capability_guard(
    tmp_path: Path, native_pki: dict[str, bytes], fault: str
) -> None:
    env, _, _ = _prepare_server(
        tmp_path,
        native_pki,
        mutual=True,
        license_allows_exchange=fault != "unlicensed-exchange",
    )
    modeled_host: Literal["eligible", "ineligible"] = (
        "ineligible" if fault == "ineligible-host" else "eligible"
    )
    log_path = _assert_cloud_start_refused(tmp_path, env, _command(modeled_host=modeled_host))
    expected = (
        "Zablokowano utworzenie strażnika licencji"
        if fault == "ineligible-host"
        else "Licencja nie obejmuje giełdy 'binance_spot'"
    )
    assert expected in log_path.read_text(encoding="utf-8")


def _assert_cloud_start_refused(directory: Path, env: dict[str, str], command: list[str]) -> Path:
    log_path = directory / "process.log"
    with log_path.open("wb") as log:
        exit_status = subprocess.run(
            command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=15
        ).returncode

    assert exit_status == 3
    ready: dict[str, object] = json.loads((directory / "ready.json").read_bytes())
    assert ready["address"] == "booting"
    assert ready["orchestratorReady"] is False
    assert not (directory / "health.json").exists()
    return log_path
