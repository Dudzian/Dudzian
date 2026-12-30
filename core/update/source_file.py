"""Open ordinary update source files without following filesystem redirections."""

from __future__ import annotations

import importlib
import os
import re
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO


class UpdateSourceError(ValueError):
    """The source cannot be opened under the update file contract."""


@contextmanager
def _descriptor_stream(descriptor: int) -> Iterator[BinaryIO]:
    # The stream borrows the descriptor, even if its constructor fails.
    # On Windows, closing the CRT descriptor also closes its native handle.
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            yield stream
    finally:
        os.close(descriptor)


@contextmanager
def _posix_file(path: Path) -> Iterator[BinaryIO]:
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise UpdateSourceError("Safe update source opening is unavailable")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as parents:
        parent = os.open(path.anchor, directory_flags)
        parents.callback(os.close, parent)
        for part in path.parts[1:-1]:
            parent = os.open(part, directory_flags, dir_fd=parent)
            parents.callback(os.close, parent)
        initial = os.stat(path.name, follow_symlinks=False, dir_fd=parent)
        if not stat.S_ISREG(initial.st_mode):
            raise UpdateSourceError("Update source must be a regular file")
        descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with _descriptor_stream(descriptor) as stream:
            actual = os.fstat(stream.fileno())
            if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(initial, actual):
                raise UpdateSourceError("Update source changed while opening")
            yield stream


_WINDOWS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)


@contextmanager
def _windows_file(path: Path) -> Iterator[BinaryIO]:
    import ctypes
    from ctypes import wintypes

    # Use a drive path and reject DOS devices and alternate data streams.
    if not re.fullmatch(r"[a-zA-Z]:", path.drive) or any(
        ":" in part
        or part.endswith((" ", "."))
        or _WINDOWS_DEVICE.fullmatch(part.split(".", 1)[0].rstrip())
        for part in path.parts[1:]
    ):
        raise UpdateSourceError("Unsupported Windows update source path")

    class AttributeTag(ctypes.Structure):
        _fields_ = [("attributes", wintypes.DWORD), ("tag", wintypes.DWORD)]

    loader = getattr(ctypes, "WinDLL", None)
    if loader is None:
        raise UpdateSourceError("Safe update source opening is unavailable")
    kernel = loader("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileType.argtypes = (wintypes.HANDLE,)
    kernel.GetFileType.restype = wintypes.DWORD
    kernel.GetFileInformationByHandleEx.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(AttributeTag),
        wintypes.DWORD,
    )
    kernel.GetFileInformationByHandleEx.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL

    def open_handle(candidate: Path, *, directory: bool) -> int:
        handle = kernel.CreateFileW(
            str(candidate),
            0x80 if directory else 0x80000000,  # FILE_READ_ATTRIBUTES or GENERIC_READ
            0x3 if directory else 0x1,  # Keep the path pinned without sharing deletion.
            None,
            3,  # OPEN_EXISTING
            0x00200000 | (0x02000000 if directory else 0),  # Reparse point, backup semantics
            None,
        )
        if not isinstance(handle, int) or handle == ctypes.c_void_p(-1).value:
            raise OSError("Cannot open update source")
        return handle

    def qualify(handle: int, *, directory: bool) -> None:
        info = AttributeTag()
        if (
            kernel.GetFileType(handle) != 1  # FILE_TYPE_DISK
            or not kernel.GetFileInformationByHandleEx(
                handle,
                9,
                ctypes.byref(info),
                ctypes.sizeof(info),  # FileAttributeTagInfo
            )
            or info.attributes & 0x440  # FILE_ATTRIBUTE_REPARSE_POINT or DEVICE
            or bool(info.attributes & 0x10) != directory  # FILE_ATTRIBUTE_DIRECTORY
        ):
            raise UpdateSourceError(
                "Update source path must contain ordinary files and directories"
            )

    with ExitStack() as parents:
        for directory in reversed(path.parents):
            handle = open_handle(directory, directory=True)
            parents.callback(kernel.CloseHandle, handle)
            qualify(handle, directory=True)

        initial = path.lstat()
        if not stat.S_ISREG(initial.st_mode) or getattr(initial, "st_file_attributes", 0) & 0x440:
            raise UpdateSourceError("Update source must be a regular file")
        handle = open_handle(path, directory=False)
        try:
            qualify(handle, directory=False)
            msvcrt = importlib.import_module("msvcrt")
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except BaseException:
            kernel.CloseHandle(handle)
            raise
        with _descriptor_stream(descriptor) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise UpdateSourceError("Update source must be a regular file")
            yield stream


@contextmanager
def open_update_source(path: Path) -> Iterator[BinaryIO]:
    path = path.absolute()
    if not path.name or ".." in path.parts or "\x00" in str(path):
        raise UpdateSourceError("Unsupported update source path")
    opener = _windows_file if os.name == "nt" else _posix_file
    with opener(path) as stream:
        yield stream
