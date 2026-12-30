"""Bounded, non-echoing key input for the OEM desktop command-line tools."""

from __future__ import annotations

import argparse
import sys
from typing import BinaryIO, NoReturn


MAX_HMAC_KEY_INPUT = 4096


class DesktopUpdateParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # A legacy invocation can still contain credentials in its arguments.
        self.exit(2, "Invalid OEM desktop arguments. See --help.\n")


def read_hmac_key(source: BinaryIO) -> bytes:
    try:
        if source.isatty():
            raise SystemExit("OEM HMAC key requires a redirected input stream")
        data = source.read(MAX_HMAC_KEY_INPUT + 1)
    except (OSError, ValueError):
        raise SystemExit("Cannot read OEM HMAC key") from None

    if len(data) > MAX_HMAC_KEY_INPUT:
        raise SystemExit("OEM HMAC key exceeds the input size limit")
    key = data.rstrip(b"\r\n")
    if not key:
        raise SystemExit("OEM HMAC key must be nonempty")
    try:
        key.decode("utf-8")
    except UnicodeDecodeError:
        raise SystemExit("OEM HMAC key must be UTF-8") from None
    return key


def read_hmac_key_stdin() -> bytes:
    try:
        source = sys.stdin.buffer
    except AttributeError:
        raise SystemExit("OEM HMAC key requires redirected standard input") from None
    return read_hmac_key(source)
