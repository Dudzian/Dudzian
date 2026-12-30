"""Credential handling shared by the offline package command-line tools."""

from __future__ import annotations

import argparse
import base64
import os
import stat
from pathlib import Path
from typing import NoReturn

from scripts._cli_common import decode_cli_secret
from scripts._desktop_update_cli import MAX_HMAC_KEY_INPUT, read_hmac_key_stdin


class OfflineUpdateParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        # argparse errors can include the value supplied to a legacy option.
        self.exit(2, "Nieprawidłowe argumenty aktualizacji offline. Zobacz --help.\n")


class SingleKeyFile(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None) -> None:
        if getattr(namespace, self.dest) is not None:
            parser.error("Wymagane jest jedno źródło klucza HMAC")
        setattr(namespace, self.dest, values)


def add_release_key_options(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument(
        "--signing-key-stdin",
        action="store_true",
        required=required,
        help="Wczytaj materiał HMAC z przekierowanego stdin",
    )
    parser.add_argument("--signing-key-id", help="Identyfikator klucza HMAC")


def read_release_key(args: argparse.Namespace) -> tuple[str | None, bytes | None]:
    if not args.signing_key_stdin:
        if args.signing_key_id is not None:
            raise SystemExit("--signing-key-id wymaga źródła klucza")
        return None, None
    raw = read_hmac_key_stdin()
    if any(byte in raw for byte in (b"\r", b"\n", b"\x00")):
        raise SystemExit("Materiał HMAC musi zajmować jeden wiersz")
    text = raw.decode("utf-8").strip()
    try:
        if text.startswith("hex:"):
            key = bytes.fromhex(text[4:])
        elif text.startswith("base64:"):
            key = base64.b64decode(text[7:], validate=True)
        elif text.startswith("utf8:"):
            key = text[5:].encode("utf-8")
        else:
            key = decode_cli_secret(text)
    except ValueError:
        raise SystemExit("Niepoprawne kodowanie klucza HMAC") from None
    if not key:
        raise SystemExit("Klucz HMAC nie może być pusty")
    return (args.signing_key_id or "").strip() or None, key


def read_package_key_file(path: Path, *, strip: bool = True) -> bytes:
    path = path.expanduser()
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise SystemExit("Klucz HMAC wymaga zwykłego pliku")
            raw = source.read(MAX_HMAC_KEY_INPUT + 1)
    except (OSError, ValueError):
        raise SystemExit("Nie można odczytać pliku klucza HMAC") from None
    if len(raw) > MAX_HMAC_KEY_INPUT:
        raise SystemExit("Plik klucza HMAC przekracza limit rozmiaru")
    if not raw or (strip and not raw.strip()):
        raise SystemExit("Klucz HMAC nie może być pusty")
    return raw.strip() if strip else raw
