"""Check descriptor ownership with local files and a simulated Win32 API."""

import ctypes
import os
from pathlib import PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from core.update import source_file


@pytest.mark.parametrize("event", ["success", "wrap", "validate", "read", "consumer"])
def test_posix_descriptor_has_one_owner(tmp_path, monkeypatch, event):
    if os.name != "posix":
        pytest.skip("POSIX ownership contract")
    path = tmp_path / "source"
    path.write_bytes(b"fixture")
    descriptors = []
    os_open, os_close, fdopen, fstat = os.open, os.close, os.fdopen, os.fstat
    closed = []

    def track_open(name, *args, **kwargs):
        descriptor = os_open(name, *args, **kwargs)
        descriptors.append(descriptor)
        return descriptor

    def track_close(descriptor):
        closed.append(descriptor)
        os_close(descriptor)

    def wrap(descriptor, mode, *, closefd):
        assert not closefd
        if event == "wrap":
            raise OSError("fixture failure")
        if event == "read":
            borrowed = fdopen(descriptor, mode, closefd=closefd)
            monkeypatch.setattr(borrowed, "read", Mock(side_effect=OSError("fixture failure")))
            return borrowed
        return fdopen(descriptor, mode, closefd=closefd)

    def qualify(descriptor):
        if event == "validate":
            raise OSError("fixture failure")
        return fstat(descriptor)

    def read_source():
        with source_file.open_update_source(path) as stream:
            assert stream.read() == b"fixture"
            if event == "consumer":
                raise OSError("fixture failure")

    with monkeypatch.context() as changes:
        changes.setattr(os, "open", track_open)
        changes.setattr(os, "close", track_close)
        changes.setattr(os, "fdopen", wrap)
        changes.setattr(os, "fstat", qualify)
        if event == "success":
            read_source()
        else:
            with pytest.raises(OSError, match="fixture failure"):
                read_source()
    assert closed == list(reversed(descriptors))
    for descriptor in descriptors:
        with pytest.raises(OSError):
            fstat(descriptor)


@pytest.mark.parametrize("event", ["transfer-fails", "wrap-fails", "success"])
def test_win32_handle_transfers_to_crt_once(tmp_path, monkeypatch, event):
    if os.name != "posix":
        pytest.skip("Win32 API simulation uses POSIX fixture descriptors")
    local = tmp_path / "source"
    local.write_bytes(b"fixture")
    native_directory, native_file = 21, 22
    kernel = SimpleNamespace(
        CloseHandle=Mock(),
        CreateFileW=Mock(side_effect=[native_directory, native_file]),
        GetFileType=Mock(return_value=1),
        GetFileInformationByHandleEx=Mock(),
    )

    def qualify(handle, _kind, info, _size):
        info._obj.attributes = 0x10 if handle == native_directory else 0
        return True

    kernel.GetFileInformationByHandleEx.side_effect = qualify
    opened, closed = [], []
    original_import = source_file.importlib.import_module
    os_close, fdopen = os.close, os.fdopen

    def convert(handle, flags):
        assert handle == native_file
        if event == "transfer-fails":
            raise OSError("fixture transfer failure")
        crt_descriptor = os.open(local, flags)
        opened.append(crt_descriptor)
        return crt_descriptor

    def import_module(name):
        if name == "msvcrt":
            return SimpleNamespace(open_osfhandle=convert)
        return original_import(name)

    def track_close(fd):
        closed.append(fd)
        os_close(fd)

    def wrap(fd, mode, *, closefd):
        assert not closefd
        if event == "wrap-fails":
            raise OSError("fixture wrapper failure")
        return fdopen(fd, mode, closefd=closefd)

    def read_source():
        with source_file._windows_file(PureWindowsPath("C:/source")) as stream:
            assert stream.read() == b"fixture"

    with monkeypatch.context() as changes:
        changes.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
        changes.setattr(PureWindowsPath, "lstat", lambda _path: local.stat(), raising=False)
        changes.setattr(source_file.importlib, "import_module", import_module)
        changes.setattr(os, "fdopen", wrap)
        changes.setattr(os, "close", track_close)
        if event == "success":
            read_source()
        else:
            with pytest.raises(OSError, match="fixture"):
                read_source()

    if event == "transfer-fails":
        assert opened == closed == []
        assert kernel.CloseHandle.call_args_list == [call(native_file), call(native_directory)]
    else:
        (descriptor,) = opened
        assert closed == [descriptor]
        assert kernel.CloseHandle.call_args_list == [call(native_directory)]
        with pytest.raises(OSError):
            os.fstat(descriptor)
