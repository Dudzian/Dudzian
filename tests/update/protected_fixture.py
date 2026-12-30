"""Private, synthetic update key for tests that exercise the real file reader."""

import importlib
import os
from pathlib import Path


def _restrict_to_process_user(path: Path) -> None:
    security = importlib.import_module("win32security")
    api = importlib.import_module("win32api")
    token = security.OpenProcessToken(api.GetCurrentProcess(), 0x8)
    try:
        user = security.GetTokenInformation(token, security.TokenUser)
        sid = user[0] if isinstance(user, tuple) else user
    finally:
        token.Close()
    acl = security.ACL()
    acl.AddAccessAllowedAce(2, 0x1F01FF, sid)
    security.SetNamedSecurityInfo(
        str(path),
        security.SE_FILE_OBJECT,
        security.PROTECTED_DACL_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION,
        None,
        None,
        acl,
        None,
    )
    actual = security.GetNamedSecurityInfo(
        str(path), security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION
    ).GetSecurityDescriptorDacl()
    assert actual.GetAceCount() == 1
    ace = actual.GetAce(0)
    assert ace[0] == (0, 0) and ace[1] == 0x1F01FF
    assert security.ConvertSidToStringSid(ace[-1]) == security.ConvertSidToStringSid(sid)


def write_test_key(path: Path, content: bytes) -> Path:
    if os.name == "nt":
        # Never change permissions of pytest's root or any inherited ancestor.
        private = path.parent / "private-update-key"
        private.mkdir()
        _restrict_to_process_user(private)
        path = private / path.name
        path.touch(exist_ok=False)
        _restrict_to_process_user(path)
    else:
        path.touch(mode=0o600, exist_ok=False)
    path.write_bytes(content)
    return path
