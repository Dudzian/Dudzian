"""Read an existing license credential without provisioning a keyring."""

import os
import sys
from configparser import Error as ConfigError, RawConfigParser
from importlib import import_module
from importlib.metadata import entry_points
from types import ModuleType
from typing import Any

from bot_core.security.license_dbus import open_diagnostic_bus
from bot_core.security.license_macos import read_macos_password


_NATIVE_BACKENDS = {
    "keyring.backends.SecretService.Keyring",
    "keyring.backends.Windows.WinVaultKeyring",
    "keyring.backends.macOS.Keyring",
}
_CHAINER = "keyring.backends.chainer.ChainerBackend"
_SECRET_SERVICE = "keyring.backends.SecretService.Keyring"
_SECRET_BUS_NAME = "org.freedesktop.secrets"
_SECRET_SERVICE_READS = {
    ("org.freedesktop.DBus.Properties", "Get"),
    ("org.freedesktop.Secret.Collection", "SearchItems"),
    ("org.freedesktop.Secret.Service", "OpenSession"),
    ("org.freedesktop.Secret.Item", "GetSecret"),
}
_BUILTIN_PLUGINS = {
    "keyring.backends.SecretService",
    "keyring.backends.Windows",
    "keyring.backends.chainer",
    "keyring.backends.kwallet",
    "keyring.backends.libsecret",
    "keyring.backends.macOS",
}


def _builtin_discovery_only(core: ModuleType) -> bool:
    # Lazy discovery can run plugin initializers, constructors and priorities.
    # A registered third-party class or discovery callback is equally unverified.
    return (
        core.backend._limit is None
        and all(entry.value in _BUILTIN_PLUGINS for entry in entry_points(group="keyring.backends"))
        and all(
            backend.__module__ in _BUILTIN_PLUGINS
            or backend.__module__ in {"keyring.backends.fail", "keyring.backends.null"}
            for backend in core.backend.KeyringBackend._classes
        )
    )


def _configured_backend(core: ModuleType) -> str | None:
    explicit = os.environ.get("PYTHON_KEYRING_BACKEND")
    if explicit is not None:
        return explicit
    config = RawConfigParser()
    config.read(core._config_path(), encoding="utf-8")
    if config.has_option("backend", "keyring-path"):
        return ""
    configured = config.get("backend", "default-keyring", fallback=None)
    return configured.strip() if configured is not None else None


def _linux_secret_service(core: ModuleType, selected: object) -> object:
    native = import_module("keyring.backends.SecretService")
    chain = import_module("keyring.backends.chainer")
    if type(selected) is native.Keyring:
        return selected
    if selected is not None and type(selected) is not chain.ChainerBackend:
        return None
    configured = _configured_backend(core) if selected is None else _CHAINER
    if configured == _SECRET_SERVICE:
        return native.Keyring()
    if configured not in (None, _CHAINER) or not _builtin_discovery_only(core):
        return None

    # Keyring's discovery and ChainerBackend.backends evaluate every priority.
    # The libsecret priority opens a service session, which can start the daemon.
    # Reuse an already enumerated native member or construct just that backend.
    known = getattr(core.backend.get_all_keyring, "saved_result", None)
    if known is not None:
        return next((backend for backend in known if type(backend) is native.Keyring), None)
    return native.Keyring()


class _PinnedSecretService:
    """Limit SecretStorage requests to the existing unique D-Bus owner."""

    def __init__(self, bus: Any) -> None:
        self._bus = bus
        self._names = import_module("jeepney.bus_messages").message_bus
        self._unwrap = import_module("jeepney.wrappers").unwrap_msg
        wire = import_module("jeepney.low_level")
        self._fields = wire.HeaderFields
        self._no_auto_start = wire.MessageFlag.no_auto_start
        self._owner = self._get_owner()

    def _get_owner(self) -> str:
        query = self._names.GetNameOwner(_SECRET_BUS_NAME)
        (owner,) = self._unwrap(self._bus.send_and_get_reply(query))
        if not isinstance(owner, str) or not owner.startswith(":"):
            raise OSError("Secret Service did not have a unique D-Bus owner")
        return owner

    def confirm_owner(self) -> None:
        if self._get_owner() != self._owner:
            raise OSError("Secret Service changed D-Bus owner")

    def send_and_get_reply(self, message: Any) -> Any:
        fields = message.header.fields
        destination = fields.get(self._fields.destination)
        operation = (fields.get(self._fields.interface), fields.get(self._fields.member))
        if destination != _SECRET_BUS_NAME or operation not in _SECRET_SERVICE_READS:
            raise OSError("Unsupported diagnostic Secret Service request")
        self.confirm_owner()
        fields[self._fields.destination] = self._owner
        message.header.flags |= self._no_auto_start
        return self._bus.send_and_get_reply(message)


def _secret_service_record(backend: Any, service: str, username: str) -> object:
    try:
        collection_module = import_module("secretstorage.collection")
        storage = import_module("secretstorage")
        dbus = import_module("jeepney.wrappers")
    except ImportError:
        return None
    try:
        with open_diagnostic_bus() as bus:
            connection = _PinnedSecretService(bus)
            # Collection only looks up the object. get_default_collection can create it.
            if hasattr(backend, "preferred_collection"):
                collection = collection_module.Collection(connection, backend.preferred_collection)
            else:
                collection = collection_module.Collection(connection)
            if collection.is_locked():
                return None
            for item in collection.search_items(backend._query(service, username)):
                if item.is_locked():
                    return None
                record = item.get_secret()
                connection.confirm_owner()
                return record.decode("utf-8")
    except (ImportError, storage.SecretStorageException, dbus.DBusErrorResponse, OSError):
        return None
    return None


def read_existing_password(service: str, username: str) -> object:
    """Use the selected native backend or the safe members of its chain."""
    if sys.platform.startswith("linux"):
        try:
            keyring = import_module("keyring")
            core = import_module("keyring.core")
            if not callable(getattr(keyring, "get_keyring", None)):
                return None
            native = _linux_secret_service(core, core._keyring_backend)
        except (ImportError, OSError, RuntimeError, ConfigError, UnicodeError):
            return None
        return None if native is None else _secret_service_record(native, service, username)

    try:
        keyring = import_module("keyring")
        core = import_module("keyring.core")
        if not callable(getattr(keyring, "get_keyring", None)):
            return None
        selected: object = core._keyring_backend
        chain = import_module("keyring.backends.chainer")
        if selected is None:
            configured = _configured_backend(core)
            if configured is not None and configured not in _NATIVE_BACKENDS | {_CHAINER}:
                return None
            if configured in (None, _CHAINER) and not _builtin_discovery_only(core):
                return None
            selected = keyring.get_keyring()
        if type(selected) is chain.ChainerBackend:
            if not _builtin_discovery_only(core):
                return None
            candidates = chain.ChainerBackend.backends
        else:
            candidates = (selected,)
    except (ImportError, OSError, RuntimeError, ConfigError, UnicodeError):
        return None

    for backend in candidates:
        backend_class = type(backend)
        if f"{backend_class.__module__}.{backend_class.__name__}" not in _NATIVE_BACKENDS:
            continue
        module = import_module(backend_class.__module__)
        if backend_class is getattr(module, "Keyring", None):
            if backend_class.__module__ == "keyring.backends.SecretService":
                try:
                    record = _secret_service_record(backend, service, username)
                except ImportError:
                    continue
            else:
                record = read_macos_password(service, username)
        elif backend_class is getattr(module, "WinVaultKeyring", None):
            if module.missing_deps:
                continue
            try:
                record = module.WinVaultKeyring.get_password(backend, service, username)
            except (module.pywintypes.error, OSError):
                return None
        else:
            continue
        if record is not None:
            return record
    return None
