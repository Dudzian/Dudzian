"""Bounded reads from the operator's protected update key file."""

from __future__ import annotations

import base64
import binascii
import importlib
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path


class TrustedUpdateKeyError(ValueError):
    """The configured source did not supply trusted HMAC key material."""


MAX_KEY_BYTES = 4096


@contextmanager
def _posix_key_descriptor(path: Path) -> Iterator[int]:
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY") | getattr(os, "O_NOFOLLOW")
    with ExitStack() as handles:
        parent = os.open(path.anchor, directory_flags)
        handles.callback(os.close, parent)
        trusted = {0, getattr(os, "geteuid")()}
        parts = path.parts[1:-1]
        for index, part in enumerate(parts):
            parent = os.open(part, directory_flags, dir_fd=parent)
            handles.callback(os.close, parent)
            info = os.fstat(parent)
            sticky_ancestor = index < len(parts) - 1 and bool(info.st_mode & stat.S_ISVTX)
            if info.st_uid not in trusted or (info.st_mode & 0o022 and not sticky_ancestor):
                raise TrustedUpdateKeyError("Katalog klucza aktualizacji ma niezaufane uprawnienia")
        fd = os.open(
            path.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW") | os.O_NONBLOCK, dir_fd=parent
        )
        handles.callback(os.close, fd)
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid not in trusted
            or info.st_mode & 0o077
        ):
            raise TrustedUpdateKeyError("Plik klucza aktualizacji ma niezaufane uprawnienia")
        yield fd


@contextmanager
def _windows_key_descriptor(path: Path) -> Iterator[int]:
    from bot_core.windows_custody_filesystem import _qualify, pinned_directory

    with pinned_directory(path.parent) as (native, trusted):
        files, security, _ = native
        handle = files.CreateFile(
            str(path),
            0x80020000,  # GENERIC_READ and READ_CONTROL
            0x1,  # Share reads while pinning the bytes and the ACL.
            None,
            3,  # OPEN_EXISTING
            0x00200000,  # FILE_FLAG_OPEN_REPARSE_POINT
            None,
        )
        try:
            _qualify(handle, path, native, trusted, directory=False, custody=True)
            descriptor = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT, 0x1 | 0x4)
            dacl = descriptor.GetSecurityDescriptorDacl()
            for index in range(dacl.GetAceCount()):
                ace = dacl.GetAce(index)
                kind, flags = ace[0]
                if kind in (0, 5) and not flags & 0x08 and ace[1] & 0x90000001:
                    if security.ConvertSidToStringSid(ace[-1]) not in trusted:
                        raise TrustedUpdateKeyError("DACL pliku klucza udostępnia jego treść")
            msvcrt = importlib.import_module("msvcrt")
            fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
            handle.Detach()
            handle = None
        finally:
            if handle is not None:
                handle.Close()
        try:
            yield fd
        finally:
            os.close(fd)


def read_trusted_hmac_key(path: Path) -> bytes:
    """Read one explicitly encoded key without reporting material or its location."""

    path = Path(os.path.abspath(path.expanduser()))
    if not path.name:
        raise TrustedUpdateKeyError("Wymagany jest zaufany plik klucza HMAC")
    opener = _windows_key_descriptor if os.name == "nt" else _posix_key_descriptor
    try:
        with opener(path) as fd, open(fd, "rb", closefd=False) as source:
            raw = source.read(MAX_KEY_BYTES + 1)
    except TrustedUpdateKeyError:
        raise
    except Exception:
        raise TrustedUpdateKeyError("Nie można bezpiecznie odczytać pliku klucza HMAC") from None
    if len(raw) > MAX_KEY_BYTES:
        raise TrustedUpdateKeyError("Plik klucza HMAC przekracza limit rozmiaru")
    encoding, separator, material = raw.removesuffix(b"\n").removesuffix(b"\r").partition(b":")
    if not separator or not material.strip() or any(byte in material for byte in (0, 10, 13)):
        raise TrustedUpdateKeyError("Nieprawidłowy format pliku klucza HMAC")
    try:
        if encoding == b"hex":
            key = binascii.unhexlify(material)
        elif encoding == b"base64":
            key = base64.b64decode(material, validate=True)
        elif encoding == b"utf8":
            material.decode("utf-8", errors="strict")
            key = material
        else:
            key = b""
    except (ValueError, binascii.Error):
        raise TrustedUpdateKeyError("Nieprawidłowy format pliku klucza HMAC") from None
    if not key:
        raise TrustedUpdateKeyError("Nieprawidłowy format pliku klucza HMAC")
    return key
