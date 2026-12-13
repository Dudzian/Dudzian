from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import socket
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from bot_core.security import ui_bridge
from bot_core.security.license_service import LicenseStateTamperedError
from tests.security.test_license_diagnostic_keyring import signed_history as signed_history


@contextmanager
def scripted_bus(path, stage):
    wire = pytest.importorskip("jeepney.low_level")
    wrappers = pytest.importorskip("jeepney.wrappers")
    state = SimpleNamespace(operations=[], closed=False)

    def serve(listener):
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(16)

            def read_line():
                line = bytearray()
                while not line.endswith(b"\r\n"):
                    chunk = connection.recv(1)
                    if not chunk:
                        state.closed = True
                        return bytes(line)
                    line.extend(chunk)
                return bytes(line)

            def expect_close():
                data = connection.recv(1)
                state.closed = data == b""
                assert not data, "another operation arrived after the diagnostic deadline"

            assert read_line().startswith(b"\0AUTH EXTERNAL ")
            if stage == "auth":
                expect_close()
                return
            connection.sendall(b"OK 12345678901234567890123456789012\r\n")
            assert read_line() == b"BEGIN\r\n"
            parser = wire.Parser()
            while True:
                request = parser.get_next_message()
                if request is None:
                    data = connection.recv(4096)
                    if not data:
                        state.closed = True
                        return
                    parser.add_data(data)
                    continue
                member = request.header.fields[wire.HeaderFields.member]
                state.operations.append(member)
                if (stage, member) in {
                    ("hello", "Hello"),
                    ("addmatch", "AddMatch"),
                    ("reply", "Get"),
                }:
                    expect_close()
                    return
                if stage == "shared":
                    sleep(0.10)
                    if len(state.operations) == 3:
                        expect_close()
                        return
                if member in {"Hello", "GetNameOwner"}:
                    value = ":1.4" if member == "Hello" else ":1.47"
                    reply = wrappers.new_method_return(request, "s", (value,))
                elif member == "AddMatch":
                    reply = wrappers.new_method_return(request)
                else:
                    assert member == "Get"
                    assert request.header.fields[wire.HeaderFields.destination] == ":1.47"
                    assert request.header.flags & wire.MessageFlag.no_auto_start
                    reply = wrappers.new_error(request, "org.freedesktop.DBus.Error.UnknownObject")
                connection.sendall(reply.serialise(serial=len(state.operations)))

    with socket.socket(socket.AF_UNIX) as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(str(path))
        listener.listen(1)
        listener.settimeout(3)
        task = pool.submit(serve, listener)
        try:
            yield state
        finally:
            task.result(timeout=17)


@pytest.mark.parametrize(
    ("stage", "entry", "disk"),
    [
        ("auth", "service", True),
        ("hello", "service", True),
        ("hello", "qt", False),
        ("addmatch", "qt", True),
        ("reply", "service", False),
        ("shared", "qt", True),
    ],
)
def test_diagnostic_dbus_budget_closes_connection(
    tmp_path, monkeypatch, signed_history, stage, entry, disk
):
    core = pytest.importorskip("keyring.core")
    secret_service = pytest.importorskip("keyring.backends.SecretService")
    budget = 5.0 if os.environ.get("SECURITY_3280_MEASURE_DEFAULT") == "1" else 0.25
    try:
        from bot_core.security import license_dbus
    except ImportError:
        pass  # Run the same socket probe on the pre-fix revision.
    else:
        if budget != 5.0:
            monkeypatch.setattr(license_dbus, "_DBUS_READ_SECONDS", budget)
    service, bundle, expected = signed_history
    monkeypatch.setattr(core, "_keyring_backend", secret_service.Keyring())
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    if not disk:
        (tmp_path / "binding.key").unlink()
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    endpoint = tmp_path / "b"
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={endpoint}")

    with scripted_bus(endpoint, stage) as wire:
        start = monotonic()
        if entry == "qt":
            assert ui_bridge._read_license_summary(bundle)["status"] == (
                "active" if disk else "invalid"
            )
        elif disk:
            assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
        else:
            with pytest.raises(LicenseStateTamperedError):
                service.load_from_file(bundle, persist=False)
        elapsed = monotonic() - start
    endpoint.unlink()

    print(f"{stage}: {elapsed:.3f}s, socket closed={wire.closed}, calls={wire.operations}")
    assert wire.closed
    assert "AddMatch" not in wire.operations
    assert elapsed < budget + 0.75
    if stage != "addmatch":
        assert elapsed >= budget - 0.05
    if stage == "shared":
        assert wire.operations == ["Hello", "GetNameOwner", "GetNameOwner"]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
