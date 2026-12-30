"""Shared pre-import check for both native jobs. Execute from verified Git stdin."""

import hashlib
from pathlib import Path
import re
import stat
import subprocess
import sys

WINVAULT = {
    "tests/update/winvault_gate.py",
    "tests/update/winvault_probe.py",
    "tests/update/winvault_qualification.py",
    "tests/update/winvault.lock",
    "bot_core/security/license_keyring.py",
    "bot_core/security/license_macos.py",
    "bot_core/security/license_dbus.py",
}


def check_path(path: Path) -> bool:
    """Reject redirects before descent, including Windows junctions on Python 3.11."""
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or (sys.platform == "win32" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        or path.resolve(strict=True) != path.absolute()
    ):
        raise ValueError("redirected path")
    if stat.S_ISDIR(info.st_mode):
        return True
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unexpected file type")
    return False


def read_file(path: Path) -> bytes:
    if check_path(path):
        raise ValueError("expected regular file")
    return path.read_bytes()


def inventory(stage: Path, job: str, tree_sha256: str) -> dict[str, str]:
    root = stage / "source"
    if not check_path(stage) or not check_path(root):
        raise ValueError("invalid root")
    tree = read_file(stage / "tree")
    if not tree.endswith(b"\0") or hashlib.sha256(tree).hexdigest() != tree_sha256:
        raise ValueError("Git inventory mismatch")
    expected = {}
    for record in tree[:-1].split(b"\0"):
        info, raw_name = record.split(b"\t", 1)
        mode, kind, oid = info.split()
        name = raw_name.decode()
        if (mode, kind) != (b"100644", b"blob") or not re.fullmatch(rb"[0-9a-f]{40}", oid):
            raise ValueError("unexpected Git object")
        if (
            name in expected
            or "\\" in name
            or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise ValueError("invalid Git path")
        expected[name] = oid.decode()
    if job == "winvault":
        if expected.keys() != WINVAULT:
            raise ValueError("WinVault inventory mismatch")
    elif job == "winvault-cha":
        paths = read_file(stage / "paths").decode("ascii").splitlines()
        extra = sorted(p for p in expected if not p.startswith(("bot_core/", "tests/")))
        if (
            len(extra) != 20
            or extra != paths
            or not all(p.startswith("deployment/") for p in extra)
        ):
            raise ValueError("deployment inventory mismatch")
    else:
        raise ValueError("unexpected job")

    return expected


def check_blob(name: str, data: bytes, oid: str, phase: str) -> None:
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data).hexdigest() != oid:
        # Only names from the digest-bound inventory, never content or arbitrary paths.
        raise ValueError(f"Git blob mismatch {phase} {ascii(name)[:180]}")


def materialize(root: Path, expected: dict[str, str]) -> None:
    """Read raw blobs by full object ID. No checkout, filters or EOL conversion."""
    if any(root.iterdir()):
        raise ValueError("nonempty destination")
    request = "".join(oid + "\n" for oid in expected.values()).encode("ascii")
    result = subprocess.run(
        ["git", "--no-replace-objects", "cat-file", "--batch"],
        input=request,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=90,
        check=True,
    )
    raw = result.stdout
    offset = 0
    for name, oid in expected.items():
        end = raw.find(b"\n", offset, offset + 80)
        prefix = (oid + " blob ").encode("ascii")
        if end < 0 or not raw.startswith(prefix, offset):
            raise ValueError(f"Git batch header {ascii(name)[:180]}")
        length = raw[offset + len(prefix) : end]
        if not length.isdigit() or str(int(length)).encode() != length:
            raise ValueError(f"Git batch size {ascii(name)[:180]}")
        offset = end + 1 + int(length)
        if raw[offset : offset + 1] != b"\n":
            raise ValueError(f"Git batch framing {ascii(name)[:180]}")
        data = raw[end + 1 : offset]
        offset += 1
        check_blob(name, data, oid, "object")
        parent = root
        for part in name.split("/")[:-1]:
            parent /= part
            parent.mkdir(exist_ok=True)
            if not check_path(parent):
                raise ValueError("invalid parent")
        with (root / name).open("xb") as target:
            if target.write(data) != len(data):
                raise ValueError(f"short write {ascii(name)[:180]}")
    if offset != len(raw):
        raise ValueError("Git batch trailing data")


def verify(stage: Path, job: str, tree_sha256: str) -> None:
    expected = inventory(stage, job, tree_sha256)
    root = stage / "source"
    # Use exact, case-sensitive relative names. Propagate directory enumeration errors.
    directories = {p.as_posix() for name in expected for p in Path(name).parents}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if check_path(path):
                if name not in directories:
                    raise ValueError("unexpected directory")
                pending.append(path)
                continue
            if name not in expected:
                raise ValueError("unexpected path")
            check_blob(name, path.read_bytes(), expected.pop(name), "disk")
    if expected:
        raise ValueError("missing path")


if __name__ == "__main__":
    _, directory, profile, digest, *action = sys.argv
    base = Path(directory).absolute()
    if action == ["materialize"]:
        materialize(base / "source", inventory(base, profile, digest))
    elif action:
        raise ValueError("unexpected operation")
    verify(base, profile, digest)
    allowed = {"source", "tree", "paths"} if profile == "winvault-cha" else {"source", "tree"}
    if {p.name for p in base.iterdir()} != allowed:
        raise ValueError("unexpected staging entry")
