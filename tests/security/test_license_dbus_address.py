from unittest.mock import Mock

import pytest

from bot_core.security import fingerprint, license_dbus, ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.security.test_license_dbus_deadline import scripted_bus
from tests.security.test_license_diagnostic_keyring import signed_history as signed_history


@pytest.mark.parametrize("entry", ["service", "qt"])
@pytest.mark.parametrize("disk", [True, False], ids=["with-disk", "no-disk"])
def test_unsupported_session_address_is_unavailable(
    monkeypatch, tmp_path, signed_history, entry, disk
):
    core = pytest.importorskip("keyring.core")
    backend = pytest.importorskip("keyring.backends.SecretService")
    service, bundle, expected = signed_history
    monkeypatch.setattr(core, "_keyring_backend", backend.Keyring())
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "tcp:host=localhost;launchd:env=unused")
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    generation = Mock(side_effect=AssertionError("secret generation"))
    save = Mock(side_effect=AssertionError("secret write"))
    monkeypatch.setattr(fingerprint.os, "urandom", generation)
    monkeypatch.setattr(fingerprint, "_write_encrypted_secret", save)
    if not disk:
        (tmp_path / "binding.key").unlink()
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    if entry == "qt":
        assert ui_bridge._read_license_summary(bundle)["status"] == (
            "active" if disk else "invalid"
        )
    elif disk:
        assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    else:
        with pytest.raises(LicenseStateTamperedError):
            service.load_from_file(bundle, persist=False)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    generation.assert_not_called()
    save.assert_not_called()


@pytest.mark.parametrize("address", [None, "unix:guid=unused"], ids=["unset", "unusable-unix"])
def test_no_usable_session_address_has_connection_error(monkeypatch, address):
    pytest.importorskip("jeepney.bus")
    if address is None:
        monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    else:
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", address)
    with pytest.raises(OSError, match="session address unavailable"):
        with license_dbus.open_diagnostic_bus():
            pytest.fail("address should be rejected before connecting")


def test_mixed_addresses_use_real_unix_transport(monkeypatch, tmp_path):
    names = pytest.importorskip("jeepney.bus_messages")
    unwrap = pytest.importorskip("jeepney.wrappers").unwrap_msg
    endpoint = tmp_path / "b"
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"tcp:host=localhost;unix:path={endpoint}")
    with scripted_bus(endpoint, "addmatch") as fixture:
        with license_dbus.open_diagnostic_bus() as connection:
            assert unwrap(
                connection.send_and_get_reply(
                    names.message_bus.GetNameOwner("org.freedesktop.secrets")
                )
            ) == (":1.47",)
    assert fixture.operations == ["Hello", "GetNameOwner"]
    assert fixture.closed


def test_unrelated_discovery_error_is_preserved(monkeypatch):
    bus = pytest.importorskip("jeepney.bus")
    monkeypatch.setattr(
        bus, "get_bus", Mock(side_effect=RuntimeError("synthetic implementation error"))
    )
    with pytest.raises(RuntimeError, match="synthetic implementation error"):
        with license_dbus.open_diagnostic_bus():
            pytest.fail("unexpected bus connection")
