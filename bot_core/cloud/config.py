"""Modele konfiguracji modułu cloudowego."""

from __future__ import annotations

import os
from collections.abc import Hashable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

# PyYAML jest opcjonalny w środowiskach bez trybu cloud
try:  # pragma: no cover - zależność środowiskowa
    import yaml as _yaml
    from yaml.nodes import MappingNode
except ModuleNotFoundError:  # pragma: no cover - brak PyYAML
    yaml: ModuleType | None = None
else:  # pragma: no cover - zależność środowiskowa
    yaml = _yaml

from bot_core.security.fingerprint import decode_secret
from bot_core.runtime._grpc_support import validate_plaintext_grpc_host


class CloudConfigError(RuntimeError):
    """Błąd walidacji konfiguracji modułu cloudowego."""


if yaml is not None:

    class _CloudConfigLoader(_yaml.SafeLoader):
        """Reject repeated mapping keys, including collisions introduced by YAML merges."""

        def flatten_mapping(self, node: MappingNode) -> None:
            if sum(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value) > 1:
                raise CloudConfigError("Powtórzony klucz scalania YAML w konfiguracji cloud.")
            super().flatten_mapping(node)
            keys: set[Hashable] = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node)
                if not isinstance(key, Hashable):
                    raise CloudConfigError("Niepoprawny klucz YAML w konfiguracji cloud.")
                if key in keys:
                    mark = key_node.start_mark
                    location = f" (wiersz {mark.line + 1})" if mark is not None else ""
                    raise CloudConfigError(f"Powtórzony klucz YAML w konfiguracji cloud{location}.")
                keys.add(key)


def _normalize_session_ttl(value: object) -> int:
    if value is None or value is False:
        return 900
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CloudConfigError("Niepoprawny czas ważności sesji cloud.")
    if value == 0:
        return 900
    try:
        seconds = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CloudConfigError("Niepoprawny czas ważności sesji cloud.") from exc
    if seconds < 0 or (isinstance(value, float) and value < 0):
        raise CloudConfigError("Czas ważności sesji cloud nie może być ujemny.")
    return max(60, seconds)


@dataclass(slots=True)
class CloudRuntimeConfig:
    """Sekcja określająca źródła konfiguracji runtime Stage6."""

    config_path: Path = Path("config/runtime.yaml")
    entrypoint: str | None = None


@dataclass(slots=True)
class CloudLicenseConfig:
    """Ustawienia kontroli licencji / HWID po stronie serwera."""

    enabled: bool = False
    bundle_path: Path | None = None
    expected_hwid: str | None = None


@dataclass(slots=True)
class CloudMarketplaceConfig:
    """Parametryzacja synchronizacji katalogu presetów."""

    refresh_interval_seconds: int = 900
    auto_reload: bool = True


@dataclass(slots=True)
class CloudAllowedClientConfig:
    """Definicja klienta dopuszczonego do trybu cloud."""

    license_id: str
    fingerprint: str
    shared_secret: bytes
    note: str | None = None
    secret_source: str | None = None
    license_bundle_path: Path | None = None


@dataclass(slots=True)
class CloudSecurityConfig:
    """Ustawienia kontroli HWID/licencji w module cloudowym."""

    require_handshake: bool = False
    session_ttl_seconds: int = 900
    audit_log_path: Path = Path("logs/security_admin.log")
    allowed_clients: tuple[CloudAllowedClientConfig, ...] = ()


@dataclass(frozen=True, slots=True)
class CloudServerTlsConfig:
    """Credentials for the loopback Cloud gRPC transport."""

    certificate_path: Path
    private_key_path: Path
    private_key_password_env: str | None = None
    client_ca_path: Path | None = None
    require_client_auth: bool = False


@dataclass(slots=True)
class CloudServerConfig:
    """Zbiorcza konfiguracja usługi cloudowej."""

    host: str = "127.0.0.1"
    port: int = 50052
    max_workers: int = 32
    log_level: str = "INFO"
    runtime: CloudRuntimeConfig = field(default_factory=CloudRuntimeConfig)
    license: CloudLicenseConfig = field(default_factory=CloudLicenseConfig)
    marketplace: CloudMarketplaceConfig = field(default_factory=CloudMarketplaceConfig)
    security: CloudSecurityConfig = field(default_factory=CloudSecurityConfig)
    tls: CloudServerTlsConfig | None = None


def validate_cloud_bind_host(host: object) -> str:
    """Keep Cloud gRPC on loopback regardless of the selected transport."""

    try:
        validated = validate_plaintext_grpc_host(host)
        if not isinstance(validated, str):
            raise ValueError("Cloud gRPC wymaga prawidłowego adresu nasłuchu.")
        return validated
    except ValueError as exc:
        raise CloudConfigError(
            "Cloud gRPC zezwala tylko na jawny adres IP loopback lub localhost."
        ) from exc


def _load_tls_config(section: object, base: Path) -> CloudServerTlsConfig | None:
    if section is None:
        return None
    if not isinstance(section, Mapping):
        raise CloudConfigError("Sekcja tls musi być mapą.")
    enabled = section.get("enabled", False)
    mutual = section.get("require_client_auth", False)
    if not isinstance(enabled, bool) or not isinstance(mutual, bool):
        raise CloudConfigError("tls.enabled i tls.require_client_auth muszą być wartościami bool.")
    for option in section:
        if option not in {
            "enabled",
            "certificate_path",
            "private_key_path",
            "private_key_password_env",
            "client_ca_path",
            "require_client_auth",
        }:
            raise CloudConfigError("Sekcja tls zawiera nieobsługiwane ustawienie.")
    certificate = _tls_path(base, section.get("certificate_path"))
    private_key = _tls_path(base, section.get("private_key_path"))
    client_ca = _tls_path(base, section.get("client_ca_path"))
    password_env = section.get("private_key_password_env")
    if password_env is not None and (
        not isinstance(password_env, str) or not password_env.isidentifier()
    ):
        raise CloudConfigError("tls.private_key_password_env wymaga nazwy zmiennej środowiskowej.")
    if not enabled:
        if any((certificate, private_key, client_ca, password_env, mutual)):
            raise CloudConfigError("Ustawienia poświadczeń wymagają tls.enabled: true.")
        return None
    if certificate is None or private_key is None:
        raise CloudConfigError("tls.enabled wymaga certificate_path i private_key_path.")
    if mutual != (client_ca is not None):
        raise CloudConfigError("tls.require_client_auth oraz tls.client_ca_path muszą być zgodne.")
    return CloudServerTlsConfig(certificate, private_key, password_env, client_ca, mutual)


def _tls_path(base: Path, value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise CloudConfigError("Ścieżka poświadczenia tls musi być niepustym tekstem.")
    # Leave the final component unresolved for the loader's no-symlink check.
    return base / Path(value).expanduser()


def _resolve_path(base: Path, value: str | Path | None) -> Path:
    path = Path(value or "").expanduser()
    if path.is_absolute():
        return path
    candidate = (base / path).resolve()
    if candidate.exists():
        return candidate
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / path).resolve()


def _validate_options(value: object, section: str, options: set[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CloudConfigError(f"Sekcja {section} musi być mapą.")
    if any(key not in options for key in value):
        raise CloudConfigError(f"Sekcja {section} zawiera nieobsługiwane ustawienie.")
    return value


def _read_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise CloudConfigError(f"Pole {field} musi być wartością bool.")
    return value


def _read_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise CloudConfigError(f"Pole {field} musi być niepustym tekstem.")
    return value


def _read_optional_text(value: object, field: str) -> str | None:
    return None if value is None else _read_text(value, field)


def _resolve_optional_path(base: Path, value: object, field: str) -> Path | None:
    return None if value is None else _resolve_path(base, _read_text(value, field))


def _normalize_interval(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(30, number)


def _load_shared_secret(entry: Mapping[str, object], base: Path) -> tuple[bytes, str]:
    env_name = _read_optional_text(
        entry.get("shared_secret_env"), "security.allowed_clients.shared_secret_env"
    )
    inline_value = _read_optional_text(
        entry.get("shared_secret"), "security.allowed_clients.shared_secret"
    )
    path_value = _read_optional_text(
        entry.get("shared_secret_path"), "security.allowed_clients.shared_secret_path"
    )
    if env_name:
        env_name = env_name.strip()
        value = os.environ.get(env_name)
        if not value:
            raise CloudConfigError(
                f"Brak wartości w zmiennej środowiskowej '{env_name}' dla wpisu allowlisty cloud."
            )
        source = f"env:{env_name}"
    elif path_value:
        resolved = _resolve_path(base, path_value)
        if not resolved.exists():
            raise CloudConfigError(f"Plik z sekretem klienta cloud nie istnieje: {resolved}")
        value = resolved.read_text(encoding="utf-8")
        source = str(resolved)
    elif inline_value:
        value = inline_value
        source = "inline"
    else:
        raise CloudConfigError("Wpis security.allowed_clients wymaga źródła sekretu.")
    try:
        decoded = decode_secret(value)
    except ValueError:
        raise CloudConfigError("Niepoprawny sekret w security.allowed_clients.") from None
    if not decoded:
        raise CloudConfigError("Wpis security.allowed_clients wymaga niepustego sekretu.")
    return decoded, source


def _parse_allowed_clients(entries: object, base: Path) -> tuple[CloudAllowedClientConfig, ...]:
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise CloudConfigError("Sekcja security.allowed_clients musi być listą obiektów.")
    section = "security.allowed_clients"
    allowed: list[CloudAllowedClientConfig] = []
    for entry in entries:
        raw = _validate_options(
            entry,
            section,
            {
                "license_id",
                "fingerprint",
                "shared_secret_env",
                "shared_secret_path",
                "shared_secret",
                "note",
                "license_bundle_path",
            },
        )
        license_id = _read_text(raw.get("license_id"), f"{section}.license_id").strip()
        fingerprint = _read_text(raw.get("fingerprint"), f"{section}.fingerprint").strip()
        bundle_path = _resolve_optional_path(
            base, raw.get("license_bundle_path"), f"{section}.license_bundle_path"
        )
        secret_bytes, source = _load_shared_secret(raw, base)
        allowed.append(
            CloudAllowedClientConfig(
                license_id=license_id,
                fingerprint=fingerprint,
                shared_secret=secret_bytes,
                note=str(raw.get("note") or "") or None,
                secret_source=source,
                license_bundle_path=bundle_path,
            )
        )
    _index_allowed_clients(allowed)
    return tuple(allowed)


def _index_allowed_clients(
    entries: Sequence[CloudAllowedClientConfig],
) -> dict[tuple[str, str], CloudAllowedClientConfig]:
    clients: dict[tuple[str, str], CloudAllowedClientConfig] = {}
    for entry in entries:
        identity = (entry.license_id.strip(), entry.fingerprint.strip())
        if not all(identity):
            continue
        if identity in clients:
            raise CloudConfigError("Powtórzona tożsamość klienta w security.allowed_clients.")
        clients[identity] = entry
    return clients


def load_cloud_server_config(path: str | Path) -> CloudServerConfig:
    """Ładuje konfigurację cloud z pliku YAML."""

    if yaml is None:
        raise CloudConfigError(
            "PyYAML nie jest zainstalowany. Zainstaluj pakiet 'pyyaml' aby wczytać konfigurację cloud."
        )

    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise CloudConfigError(f"Plik konfiguracji cloud nie istnieje: {config_path!s}")

    loader = _CloudConfigLoader(config_path.read_text(encoding="utf-8"))
    try:
        payload = loader.get_single_data()
    finally:
        loader.dispose()
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise CloudConfigError("Plik konfiguracji cloud musi zawierać obiekt mapujący")

    runtime_section = payload.get("runtime", {}) or {}
    if not isinstance(runtime_section, Mapping):
        runtime_section = {}
    runtime_cfg = CloudRuntimeConfig(
        config_path=_resolve_path(
            config_path.parent,
            runtime_section.get("config_path", "config/runtime.yaml"),
        ),
        entrypoint=runtime_section.get("entrypoint"),
    )

    license_section = _validate_options(
        payload.get("license", {}), "license", {"enabled", "bundle_path", "expected_hwid"}
    )
    license_cfg = CloudLicenseConfig(
        enabled=_read_bool(license_section.get("enabled", False), "license.enabled"),
        bundle_path=_resolve_optional_path(
            config_path.parent, license_section.get("bundle_path"), "license.bundle_path"
        ),
        expected_hwid=_read_optional_text(
            license_section.get("expected_hwid"), "license.expected_hwid"
        ),
    )
    if license_cfg.enabled and license_cfg.bundle_path is None:
        raise CloudConfigError("Włączona licencja cloud wymaga pola license.bundle_path.")

    marketplace_section = payload.get("marketplace", {}) or {}
    if not isinstance(marketplace_section, Mapping):
        marketplace_section = {}
    marketplace_cfg = CloudMarketplaceConfig(
        refresh_interval_seconds=_normalize_interval(
            marketplace_section.get("refresh_interval_seconds"),
            default=900,
        ),
        auto_reload=bool(marketplace_section.get("auto_reload", True)),
    )

    tls = _load_tls_config(payload.get("tls"), config_path.parent)

    security_section = _validate_options(
        payload.get("security", {}),
        "security",
        {"require_handshake", "session_ttl_seconds", "audit_log_path", "allowed_clients"},
    )
    audit_path = _resolve_path(
        config_path.parent,
        _read_text(
            security_section.get("audit_log_path", "logs/security_admin.log"),
            "security.audit_log_path",
        ),
    )
    security_cfg = CloudSecurityConfig(
        require_handshake=_read_bool(
            security_section.get("require_handshake", False), "security.require_handshake"
        ),
        session_ttl_seconds=_normalize_session_ttl(
            security_section.get("session_ttl_seconds", 900)
        ),
        audit_log_path=audit_path,
        allowed_clients=_parse_allowed_clients(
            security_section.get("allowed_clients", ()), config_path.parent
        ),
    )

    if security_cfg.require_handshake and not security_cfg.allowed_clients:
        raise CloudConfigError(
            "Pole security.require_handshake ustawiono na True, ale allowed_clients jest puste lub niepoprawne."
        )

    host = validate_cloud_bind_host(payload.get("host", "127.0.0.1"))
    return CloudServerConfig(
        host=host,
        port=int(payload.get("port", 50052) or 0),
        max_workers=int(payload.get("max_workers", 32) or 32),
        log_level=str(payload.get("log_level") or "INFO"),
        runtime=runtime_cfg,
        license=license_cfg,
        marketplace=marketplace_cfg,
        security=security_cfg,
        tls=tls,
    )


__all__ = [
    "CloudConfigError",
    "CloudRuntimeConfig",
    "CloudLicenseConfig",
    "CloudMarketplaceConfig",
    "CloudAllowedClientConfig",
    "CloudSecurityConfig",
    "CloudServerConfig",
    "CloudServerTlsConfig",
    "load_cloud_server_config",
    "validate_cloud_bind_host",
]
