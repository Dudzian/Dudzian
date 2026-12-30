"""Validate the YAML boundary for Cloud licensing and authorization."""

import os
from pathlib import Path

import pytest
import yaml

from bot_core.cloud.config import CloudConfigError, load_cloud_server_config
from scripts import run_cloud_service


def _write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    config = tmp_path / "cloud.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config


@pytest.mark.parametrize("section", ["license", "security"])
@pytest.mark.parametrize("value", [None, False, 0, "", [], ["entry"]])
def test_explicit_security_sections_require_mappings(
    tmp_path: Path, section: str, value: object
) -> None:
    with pytest.raises(CloudConfigError, match=section):
        load_cloud_server_config(_write_config(tmp_path, {section: value}))


@pytest.mark.parametrize(
    ("section", "values", "diagnostic"),
    [
        ("license", {"enabled": "false"}, r"license\.enabled"),
        ("license", {"enabled": 0}, r"license\.enabled"),
        ("license", {"enabled": None}, r"license\.enabled"),
        ("license", {"enabeld": True}, "license"),
        ("license", {"bundle_path": False}, r"license\.bundle_path"),
        ("license", {"bundle_path": " "}, r"license\.bundle_path"),
        ("license", {"expected_hwid": []}, r"license\.expected_hwid"),
        ("license", {"expected_hwid": " "}, r"license\.expected_hwid"),
        ("license", {"enabled": True}, r"license\.bundle_path"),
        ("security", {"require_handshake": None}, r"security\.require_handshake"),
        ("security", {"require_handshake": 0}, r"security\.require_handshake"),
        ("security", {"require_handshake": []}, r"security\.require_handshake"),
        ("security", {"require_handhsake": True}, "security"),
        ("security", {"allowed_clients": {}}, r"security\.allowed_clients"),
        ("security", {"allowed_clients": False}, r"security\.allowed_clients"),
        ("security", {"allowed_clients": None}, r"security\.allowed_clients"),
        ("security", {"allowed_clients": ""}, r"security\.allowed_clients"),
        ("security", {"audit_log_path": None}, r"security\.audit_log_path"),
        ("security", {"audit_log_path": ""}, r"security\.audit_log_path"),
        ("security", {"session_ttl_seconds": []}, "ważności sesji"),
        ("security", {"session_ttl_seconds": True}, "ważności sesji"),
    ],
)
def test_explicit_security_fields_reject_invalid_values(
    tmp_path: Path, section: str, values: dict[str, object], diagnostic: str
) -> None:
    with pytest.raises(CloudConfigError, match=diagnostic):
        load_cloud_server_config(_write_config(tmp_path, {section: values}))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("license_id", 123),
        ("fingerprint", True),
        ("license_bundle_path", False),
        ("license_bunde_path", "fixture.lic"),
        ("shared_secret", 123),
        ("shared_secret", "hex:"),
    ],
)
def test_allowlist_rejects_invalid_security_fields(
    tmp_path: Path, field: str, value: object
) -> None:
    client: dict[str, object] = {
        "license_id": "FIXTURE-1",
        "fingerprint": "HW-FIXTURE",
        "shared_secret": "unit-test-fixture",
        field: value,
    }
    config = _write_config(tmp_path, {"security": {"allowed_clients": [client]}})
    with pytest.raises(CloudConfigError, match="security.allowed_clients"):
        load_cloud_server_config(config)


@pytest.mark.parametrize("section", ["license", "security"])
def test_cloud_cli_refuses_invalid_security_config_before_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str
) -> None:
    config = _write_config(tmp_path, {section: []})
    ready_file = tmp_path / "ready.json"
    flag_checks: list[Path] = []

    def stop_before_runtime(path: Path) -> None:
        flag_checks.append(path)
        raise run_cloud_service.CloudFlagValidationError("unit-test stop before runtime")

    monkeypatch.setattr(run_cloud_service, "validate_runtime_cloud_flag", stop_before_runtime)

    assert run_cloud_service.main(["--config", str(config), "--ready-file", str(ready_file)]) == 2
    assert not flag_checks
    assert not ready_file.exists()


@pytest.mark.parametrize(
    "source",
    [
        "max_workers: 32\nmax_workers: 32\n",
        "security:\n  session_ttl_seconds: 120\n  session_ttl_seconds: 120\n",
        "defaults: &defaults {session_ttl_seconds: 120}\n"
        "security: {<<: *defaults, session_ttl_seconds: 120}\n",
        "security:\n  allowed_clients:\n"
        "    - {license_id: FIXTURE, fingerprint: HW-1, shared_secret: unit-test-fixture}\n"
        "    - {license_id: ' FIXTURE ', fingerprint: HW-1, shared_secret: unit-test-fixture}\n",
    ],
    ids=["root-key", "nested-key", "merged-key", "client-identity"],
)
def test_cloud_cli_refuses_ambiguous_configuration_before_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    config = tmp_path / "cloud.yaml"
    config.write_text(source, encoding="utf-8")
    ready_file = tmp_path / "ready.json"

    def stop_before_runtime(_path: Path) -> None:
        raise run_cloud_service.CloudFlagValidationError("unit-test stop before runtime")

    monkeypatch.setattr(run_cloud_service, "validate_runtime_cloud_flag", stop_before_runtime)

    assert run_cloud_service.main(["--config", str(config), "--ready-file", str(ready_file)]) == 2
    assert not ready_file.exists()


def test_cloud_config_accepts_nonconflicting_merge_and_distinct_clients(tmp_path: Path) -> None:
    config = tmp_path / "cloud.yaml"
    config.write_text(
        "defaults: &defaults {session_ttl_seconds: 120}\n"
        "security:\n  <<: *defaults\n  require_handshake: true\n  allowed_clients:\n"
        "    - {license_id: FIXTURE, fingerprint: HW-1, shared_secret: unit-test-fixture}\n"
        "    - {license_id: FIXTURE, fingerprint: HW-2, shared_secret: unit-test-fixture}\n",
        encoding="utf-8",
    )

    security = load_cloud_server_config(config).security

    assert security.require_handshake
    assert security.session_ttl_seconds == 120
    assert [client.fingerprint for client in security.allowed_clients] == ["HW-1", "HW-2"]


def test_cloud_cli_leaves_unset_offline_public_key_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOT_CORE_LICENSE_PUBLIC_KEY", "fixture")
    monkeypatch.delenv("BOT_CORE_LICENSE_PUBLIC_KEY")
    monkeypatch.delenv("BOT_CORE_LICENSE_PATH", raising=False)

    def stop_before_runtime(_path: Path) -> None:
        configured = [
            name
            for name in ("BOT_CORE_LICENSE_PATH", "BOT_CORE_LICENSE_PUBLIC_KEY")
            if name in os.environ
        ]
        assert not configured
        raise run_cloud_service.CloudFlagValidationError("unit-test stop before runtime")

    monkeypatch.setattr(run_cloud_service, "validate_runtime_cloud_flag", stop_before_runtime)

    assert run_cloud_service.main(["--config", str(_write_config(tmp_path, {}))]) == 4


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"license": {}, "security": {}},
        {
            "license": {"enabled": False, "bundle_path": None, "expected_hwid": None},
            "security": {"require_handshake": False, "allowed_clients": []},
        },
    ],
)
def test_optional_cloud_controls_keep_supported_disabled_config(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    config = load_cloud_server_config(_write_config(tmp_path, payload))
    assert config.license.enabled is False
    assert config.license.bundle_path is None
    assert config.security.require_handshake is False
    assert config.security.allowed_clients == ()


def test_enabled_cloud_controls_keep_paths_and_client_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOUD_FIXTURE_CREDENTIAL", "fixture-credential")
    bundle_path = tmp_path / "fixture.lic"
    audit_path = tmp_path / "audit.log"
    bundle_path.touch()
    audit_path.touch()
    path = _write_config(
        tmp_path,
        {
            "license": {"enabled": True, "bundle_path": bundle_path.name, "expected_hwid": "HW-1"},
            "security": {
                "require_handshake": True,
                "session_ttl_seconds": "120",
                "audit_log_path": audit_path.name,
                "allowed_clients": [
                    {
                        "license_id": "FIXTURE-1",
                        "fingerprint": "HW-1",
                        "shared_secret_env": "CLOUD_FIXTURE_CREDENTIAL",
                        "license_bundle_path": bundle_path.name,
                    }
                ],
            },
        },
    )

    config = load_cloud_server_config(path)

    assert config.license.enabled is True
    assert config.license.bundle_path == bundle_path
    assert config.license.expected_hwid == "HW-1"
    assert config.security.require_handshake is True
    assert config.security.session_ttl_seconds == 120
    assert config.security.audit_log_path == audit_path
    (client,) = config.security.allowed_clients
    assert (client.license_id, client.fingerprint) == ("FIXTURE-1", "HW-1")
    assert client.license_bundle_path == bundle_path
    assert client.shared_secret == b"fixture-credential"
