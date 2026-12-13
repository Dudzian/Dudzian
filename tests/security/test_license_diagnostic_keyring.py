import base64
import json
from contextlib import closing
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

from nacl.signing import SigningKey
import pytest

from bot_core.security import fingerprint, license_keyring, ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.test_security_3280_iteration4_history import service_for
from tests.test_security_license import _sample_payload, _write_license_bundle


_LEGACY_RECORD = base64.b64encode(bytes(range(48))).decode("ascii")
_JSON_RECORD = json.dumps({"version": 1, "secret_b64": _LEGACY_RECORD})
_ITEM = "/org/freedesktop/secrets/collection/synthetic/item"


@pytest.fixture
def signed_history(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "synthetic-device")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: bytes(range(48)))
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", Mock(return_value=False))
    key = SigningKey.generate()
    service = service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 4))
    bundle = tmp_path / "diagnostic.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    expected = service.load_from_file(bundle).payload_sha256
    return service, bundle, expected


@pytest.fixture
def secret_service(monkeypatch):
    core = pytest.importorskip("keyring.core")
    native = pytest.importorskip("keyring.backends.SecretService")
    collection = pytest.importorskip("secretstorage.collection")
    item = pytest.importorskip("secretstorage.item")
    failures = pytest.importorskip("secretstorage.exceptions")
    wire = pytest.importorskip("jeepney.low_level")

    def query_owner(message):
        fields = message.header.fields
        assert fields[wire.HeaderFields.member] == "GetNameOwner"
        assert message.body == ("org.freedesktop.secrets",)
        return SimpleNamespace(
            header=SimpleNamespace(message_type=wire.MessageType.method_return),
            body=(":1.42",),
        )

    bus = SimpleNamespace(close=Mock(), send_and_get_reply=query_owner)
    state = SimpleNamespace(
        mode="available", record=_JSON_RECORD.encode(), calls=[], paths=[], bus=bus
    )
    backend = native.Keyring()
    state.backend = backend

    def connect():
        if state.mode == "unavailable":
            raise failures.SecretServiceNotAvailableException("synthetic D-Bus unavailable")
        return closing(bus)

    class Address:
        def __init__(self, path, interface, connection):
            assert connection._bus is bus
            self.path = path
            state.paths.append(path)

        def get_property(self, name):
            state.calls.append((name, self.path))
            if self.path != _ITEM and state.mode == "missing":
                raise failures.ItemNotFoundException("synthetic collection absent")
            if name == "Locked":
                expected_path = _ITEM if state.mode == "locked-item" else state.paths[0]
                return (
                    state.mode in {"locked-item", "locked-collection"}
                    and self.path == expected_path
                )
            assert name == "Label"
            return "synthetic"

        def call(self, method, signature, *args):
            state.calls.append((method, self.path))
            if method == "SearchItems":
                assert signature == "a{ss}"
                assert args == (
                    {
                        "service": fingerprint.LICENSE_SECRET_KEYRING_SERVICE,
                        "username": fingerprint.LICENSE_SECRET_KEYRING_ENTRY,
                    },
                )
                return ([_ITEM] if state.record is not None else [],)
            if method == "GetSecret":
                assert self.path == _ITEM
                assert args == ("/synthetic/session",)
                return (("/synthetic/session", b"", state.record, "text/plain"),)
            pytest.fail(f"Unexpected SecretService operation {method}")

    def no_mutation(*args, **kwargs):
        pytest.fail("Diagnostic attempted to modify or unlock SecretService")

    monkeypatch.setattr(core, "_keyring_backend", backend)
    monkeypatch.setattr(license_keyring, "open_diagnostic_bus", connect)
    monkeypatch.setattr(collection, "DBusAddressWrapper", Address)
    monkeypatch.setattr(item, "DBusAddressWrapper", Address)
    monkeypatch.setattr(
        item,
        "open_session",
        lambda _: SimpleNamespace(encrypted=False, object_path="/synthetic/session"),
    )
    monkeypatch.setattr(collection, "create_collection", no_mutation)
    for method in ("unlock", "create_item", "delete"):
        monkeypatch.setattr(collection.Collection, method, no_mutation)
    for method in ("unlock", "delete", "set_secret"):
        monkeypatch.setattr(item.Item, method, no_mutation)
    for method in ("get_password", "set_password", "delete_password"):
        monkeypatch.setattr(native.Keyring, method, no_mutation)
    return state


@pytest.mark.parametrize(
    ("mode", "record", "disk", "valid"),
    [
        pytest.param("available", _JSON_RECORD.encode(), False, True, id="json"),
        pytest.param("available", _LEGACY_RECORD.encode(), False, True, id="legacy"),
        pytest.param("available", None, True, True, id="no-item-disk"),
        pytest.param("missing", None, True, True, id="no-collection-disk"),
        pytest.param("unavailable", None, True, True, id="unavailable-disk"),
        pytest.param("locked-collection", None, True, True, id="locked-collection-disk"),
        pytest.param("locked-item", _JSON_RECORD.encode(), True, True, id="locked-item-disk"),
        pytest.param("missing", None, False, False, id="no-collection-refused"),
        pytest.param("unavailable", None, False, False, id="unavailable-refused"),
    ],
)
def test_existing_secret_service_or_disk(
    tmp_path, signed_history, secret_service, mode, record, disk, valid
):
    service, bundle, expected = signed_history
    secret_service.mode = mode
    secret_service.record = record
    if not disk:
        (tmp_path / "binding.key").unlink()
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    if valid:
        assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    else:
        with pytest.raises(LicenseStateTamperedError):
            service.load_from_file(bundle, persist=False)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    assert bool(secret_service.calls) == (mode != "unavailable")
    methods = {operation for operation, _ in secret_service.calls}
    assert ("GetSecret" in methods) == (mode == "available" and record is not None)
    assert secret_service.bus.close.call_count == (0 if mode == "unavailable" else 1)


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(b"[]", id="array"),
        pytest.param(b"null", id="null"),
        pytest.param(b"42", id="number"),
        pytest.param(b"true", id="boolean"),
        pytest.param(b'"text"', id="string"),
        pytest.param(b"{}", id="missing-field"),
        pytest.param(b'{"secret_b64": 42}', id="numeric-field"),
        pytest.param(b'{"secret_b64": []}', id="array-field"),
        pytest.param(b'{"secret_b64": ""}', id="empty-field"),
        pytest.param(b'{"secret_b64": "%%%"}', id="invalid-base64"),
        pytest.param(bytes([255]), id="invalid-utf8"),
    ],
)
def test_invalid_available_record_refuses_diagnostic_and_qt(
    tmp_path, monkeypatch, signed_history, secret_service, record
):
    service, bundle, _ = signed_history
    secret_service.record = record
    disk_write = Mock(side_effect=AssertionError("diagnostic disk write"))
    monkeypatch.setattr(fingerprint, "_write_encrypted_secret", disk_write)
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(LicenseStateTamperedError):
        service.load_from_file(bundle, persist=False)
    assert ui_bridge._read_license_summary(bundle)["status"] == "invalid"
    assert secret_service.calls.count(("GetSecret", _ITEM)) == 2
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    disk_write.assert_not_called()


def test_selected_chain_skips_unaudited_member(
    monkeypatch, tmp_path, signed_history, secret_service
):
    core = pytest.importorskip("keyring.core")
    chain = pytest.importorskip("keyring.backends.chainer")
    fallback = Mock(return_value="unexpected")
    unknown = SimpleNamespace(get_password=fallback)
    monkeypatch.setattr(core, "_keyring_backend", chain.ChainerBackend())
    monkeypatch.setattr(
        core.backend.get_all_keyring,
        "saved_result",
        [unknown, secret_service.backend],
        raising=False,
    )
    secret_service.backend.preferred_collection = "/org/freedesktop/secrets/collection/synthetic"
    service, bundle, expected = signed_history
    (tmp_path / "binding.key").unlink()

    assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    assert secret_service.paths[0] == secret_service.backend.preferred_collection
    fallback.assert_not_called()


def test_unknown_selected_backend_falls_back_without_read(monkeypatch, signed_history):
    core = pytest.importorskip("keyring.core")
    backend = SimpleNamespace(get_password=Mock(side_effect=AssertionError("unknown backend read")))
    monkeypatch.setattr(core, "_keyring_backend", backend)
    service, bundle, expected = signed_history

    assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    backend.get_password.assert_not_called()


def test_cold_selection_opens_existing_secret_service(
    monkeypatch, tmp_path, signed_history, secret_service
):
    core = pytest.importorskip("keyring.core")
    storage = pytest.importorskip("secretstorage")
    monkeypatch.setattr(core, "_keyring_backend", None)
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.SecretService.Keyring")
    priority_probe = Mock(side_effect=AssertionError("unsafe discovery probe"))
    monkeypatch.setattr(storage, "check_service_availability", priority_probe)
    service, bundle, expected = signed_history
    (tmp_path / "binding.key").unlink()

    assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    assert secret_service.calls.count(("GetSecret", _ITEM)) == 1
    assert secret_service.bus.close.call_count == 1
    priority_probe.assert_not_called()


def test_cold_selection_skips_unknown_configured_backend(monkeypatch, signed_history):
    core = pytest.importorskip("keyring.core")
    monkeypatch.setattr(core, "_keyring_backend", None)
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "unverified.provider.Keyring")
    select = Mock(side_effect=AssertionError("unknown backend initialization"))
    monkeypatch.setattr(pytest.importorskip("keyring"), "get_keyring", select)
    service, bundle, expected = signed_history

    assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    select.assert_not_called()


def test_cold_discovery_skips_unknown_plugins(monkeypatch, signed_history):
    core = pytest.importorskip("keyring.core")
    monkeypatch.setattr(core, "_keyring_backend", None)
    monkeypatch.setattr(core, "_config_path", lambda: "/synthetic/keyringrc.cfg")
    monkeypatch.delenv("PYTHON_KEYRING_BACKEND", raising=False)
    monkeypatch.setattr(
        license_keyring, "entry_points", lambda **_: [SimpleNamespace(value="unknown.plugin")]
    )
    select = Mock(side_effect=AssertionError("unknown plugin initialization"))
    monkeypatch.setattr(pytest.importorskip("keyring"), "get_keyring", select)
    service, bundle, expected = signed_history

    assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    select.assert_not_called()
