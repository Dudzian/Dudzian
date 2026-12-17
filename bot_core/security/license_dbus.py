"""Deadline-bound D-Bus transport for synchronous SecretStorage reads."""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from itertools import count
import socket
from time import monotonic
from typing import Any


# Five seconds is the former per-reply limit. A local diagnostic now shares
# that budget across connection setup, authentication and every request.
_DBUS_READ_SECONDS = 5.0


class _DiagnosticBus:
    def __init__(self, transport: socket.socket, deadline: float) -> None:
        self._transport = transport
        self._deadline = deadline
        wire = import_module("jeepney.low_level")
        self._parser = wire.Parser()
        self._reply_serial = wire.HeaderFields.reply_serial
        self._replies = {wire.MessageType.method_return, wire.MessageType.error}
        self._serials = count(1)

    def _remaining(self) -> float:
        remaining = self._deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Secret Service diagnostic exceeded its D-Bus budget")
        return remaining

    def _send(self, data: bytes) -> None:
        self._transport.settimeout(self._remaining())
        self._transport.sendall(data)
        self._remaining()

    def _receive(self, size: int) -> bytes:
        self._transport.settimeout(self._remaining())
        data = self._transport.recv(size)
        self._remaining()
        if not data:
            raise ConnectionResetError("D-Bus closed the diagnostic connection")
        return data

    def initialise(self, address: str | bytes) -> None:
        auth = import_module("jeepney.auth")
        names = import_module("jeepney.bus_messages").message_bus
        unwrap = import_module("jeepney.wrappers").unwrap_msg
        self._transport.settimeout(self._remaining())
        self._transport.connect(address)
        self._remaining()
        try:
            authenticator = auth.Authenticator()
            for request in authenticator:
                if request:
                    self._send(request)
                authenticator.feed(self._receive(1024))
                self._remaining()
        except auth.AuthenticationError as exc:
            raise OSError("D-Bus diagnostic authentication failed") from exc
        self._send(auth.BEGIN)
        unwrap(self.send_and_get_reply(names.Hello()))
        self._remaining()

    def send_and_get_reply(self, message: Any) -> Any:
        serial = next(self._serials)
        self._send(message.serialise(serial=serial))
        while True:
            # Unrelated, already-buffered messages also consume the budget.
            self._remaining()
            reply = self._parser.get_next_message()
            self._remaining()
            if reply is None:
                self._parser.add_data(self._receive(4096))
            elif (
                reply.header.message_type in self._replies
                and reply.header.fields.get(self._reply_serial) == serial
            ):
                return reply


@contextmanager
def open_diagnostic_bus() -> Iterator[_DiagnosticBus]:
    deadline = monotonic() + _DBUS_READ_SECONDS
    family: int | None = getattr(socket, "AF_UNIX", None)
    if family is None:
        raise OSError("Unix sockets are unavailable for D-Bus diagnostics")
    get_bus = import_module("jeepney.bus").get_bus
    try:
        address = get_bus("SESSION")
    except (KeyError, ValueError, StopIteration) as exc:
        raise OSError("D-Bus session address unavailable") from exc
    except RuntimeError as exc:
        # Jeepney has no dedicated exception for an address with no usable transport.
        detail = str(exc)
        if (
            not detail.startswith("DBus transports (")
            or ") not supported. Supported: " not in detail
        ):
            raise
        raise OSError("D-Bus session address unavailable") from exc
    with socket.socket(family) as transport:
        connection = _DiagnosticBus(transport, deadline)
        connection.initialise(address)
        # AddMatch subscribes to prompt signals. Diagnostics never issue prompts.
        yield connection
    # Check the handoff after closing the socket, before returning the record.
    connection._remaining()
