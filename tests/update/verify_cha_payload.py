"""Read the pinned verifier from Git and check every extracted byte before import."""

import hashlib
from pathlib import Path
import sys


def verify(stage: Path) -> None:
    root = stage / "source"
    expected = {}
    for record in (stage / "tree").read_bytes().split(b"\0")[:-1]:
        info, raw_name = record.split(b"\t", 1)
        mode, kind, oid = info.split()
        if (mode, kind) != (b"100644", b"blob"):
            raise ValueError("unexpected Git object")
        expected[raw_name.decode()] = oid.decode()
    paths = (stage / "paths").read_text(encoding="ascii").splitlines()
    extra = {p for p in expected if not p.startswith(("bot_core/", "tests/"))}
    if not extra or sorted(extra) != paths:
        raise ValueError("deployment inventory mismatch")
    directories = {parent for name in expected for parent in (root / name).parents}
    for path in root.rglob("*"):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("redirected path")
        if path.is_dir() and path in directories:
            continue
        name = path.relative_to(root).as_posix()
        if name not in expected or not path.is_file():
            raise ValueError("unexpected path")
        data = path.read_bytes()
        header = f"blob {len(data)}\0".encode()
        if hashlib.sha1(header + data).hexdigest() != expected.pop(name):
            raise ValueError("Git blob mismatch")
    if expected:
        raise ValueError("missing path")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
