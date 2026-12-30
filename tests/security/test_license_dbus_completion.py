from contextlib import closing, contextmanager
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bot_core.security import license_dbus, ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.security.test_license_diagnostic_keyring import secret_service as secret_service
from tests.security.test_license_diagnostic_keyring import signed_history as signed_history


def _reply(wire, serial=1):
    return SimpleNamespace(
        header=SimpleNamespace(
            message_type=wire.MessageType.method_return,
            fields={wire.HeaderFields.reply_serial: serial},
        ),
        body=(":1.42",),
    )


@pytest.mark.parametrize("parsed_at", [4.999, 5.0, 5.01], ids=["before", "exactly", "after"])
def test_reply_must_finish_parsing_before_deadline(monkeypatch, parsed_at):
    wire = pytest.importorskip("jeepney.low_level")
    clock = [4.99]
    monkeypatch.setattr(license_dbus, "monotonic", lambda: clock[0])
    connection = license_dbus._DiagnosticBus(Mock(), 5.0)
    expected = _reply(wire)

    def parse_reply():
        assert clock[0] == 4.99
        clock[0] = parsed_at
        return expected

    connection._parser = SimpleNamespace(get_next_message=parse_reply)
    print(f"parse starts at 4.99s, finishes at {parsed_at}s, deadline 5.00s")
    if parsed_at < 5.0:
        assert connection.send_and_get_reply(Mock()) is expected
    else:
        with pytest.raises(TimeoutError):
            connection.send_and_get_reply(Mock())


def test_fragmented_unrelated_replies_share_deadline(monkeypatch):
    wire = pytest.importorskip("jeepney.low_level")
    names = pytest.importorskip("jeepney.bus_messages")
    wrappers = pytest.importorskip("jeepney.wrappers")
    clock = [1.0]
    monkeypatch.setattr(license_dbus, "monotonic", lambda: clock[0])
    unrelated = names.message_bus.Hello()
    unrelated.header.serial = 55
    packet = wrappers.new_method_return(unrelated, "s", (":1.99",)).serialise(serial=9)
    matching = names.message_bus.Hello()
    matching.header.serial = 1
    answer = wrappers.new_method_return(matching, "s", (":1.42",)).serialise(serial=10)
    fragments = iter(((2.0, packet[:9]), (4.0, packet[9:] + answer[:7]), (5.0, answer[7:])))

    def receive(_):
        clock[0], data = next(fragments)
        return data

    transport = Mock()
    transport.recv.side_effect = receive
    connection = license_dbus._DiagnosticBus(transport, 5.0)
    with pytest.raises(TimeoutError):
        connection.send_and_get_reply(names.message_bus.Hello())
    assert transport.recv.call_count == 3
    assert [call.args[0] for call in transport.settimeout.call_args_list] == [4.0, 4.0, 3.0, 1.0]


@pytest.mark.parametrize("completion", ["reply", "handoff", "close"])
def test_expired_completion_closes_socket(monkeypatch, completion):
    wire = pytest.importorskip("jeepney.low_level")
    names = pytest.importorskip("jeepney.bus_messages")
    bus = pytest.importorskip("jeepney.bus")
    clock = [0.0]
    monkeypatch.setattr(license_dbus, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bus, "get_bus", lambda _: "/unused")
    monkeypatch.setattr(license_dbus._DiagnosticBus, "initialise", lambda *_: None)
    client, peer = socket.socketpair()
    with closing(client), closing(peer):

        @contextmanager
        def transport(_):
            with client:
                yield client
            if completion == "close":
                clock[0] = 5.0

        monkeypatch.setattr(
            license_dbus, "socket", SimpleNamespace(AF_UNIX=socket.AF_UNIX, socket=transport)
        )

        def parse_reply():
            clock[0] = 5.01
            return _reply(wire)

        with pytest.raises(TimeoutError):
            with license_dbus.open_diagnostic_bus() as connection:
                if completion == "handoff":
                    clock[0] = 5.0
                elif completion == "reply":
                    connection._parser = SimpleNamespace(get_next_message=parse_reply)
                    connection.send_and_get_reply(names.message_bus.Hello())
        assert client.fileno() == -1
        peer.settimeout(1)
        while peer.recv(4096):
            pass


@pytest.mark.parametrize("entry", ["service", "qt"])
@pytest.mark.parametrize("disk", [True, False], ids=["with-disk", "no-disk"])
def test_late_final_owner_reply_is_unavailable(
    monkeypatch, tmp_path, signed_history, secret_service, entry, disk
):
    wire = pytest.importorskip("jeepney.low_level")
    service, bundle, expected = signed_history
    clock = [0.0]
    monkeypatch.setattr(license_dbus, "monotonic", lambda: clock[0])
    connection = license_dbus._DiagnosticBus(Mock(), 5.0)
    serial = 0

    def parse_reply():
        nonlocal serial
        serial += 1
        if serial == 2:
            clock[0] = 5.01
        return _reply(wire, serial)

    connection._parser = SimpleNamespace(get_next_message=parse_reply)
    secret_service.bus.send_and_get_reply = connection.send_and_get_reply
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    if not disk:
        (tmp_path / "binding.key").unlink()
    else:
        # A malformed late reply must not shadow the already valid disk binding.
        secret_service.record = b"[]"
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
    assert serial == 2
    secret_service.bus.close.assert_called_once()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
