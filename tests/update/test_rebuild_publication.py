"""Late failures must leave the same signed package usable by both consumers."""

from contextlib import AbstractContextManager
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from core.update.qt_installer import _snapshot_package
from scripts import update_package
from tests.update.protected_fixture import write_test_key


@pytest.mark.parametrize(
    "fault", ["inventory", "manifest", "replace", "cleanup", "activate", "copy"]
)
def test_failed_rebuild(tmp_path: Path, fault: str) -> None:
    output = tmp_path / "out"
    data = tmp_path / "data"
    inventory = tmp_path / "inventory.json"
    key = write_test_key(tmp_path / "key", b"utf8:synthetic-producer-key")
    inventory.write_bytes(b'{"files":[]}')
    data.write_bytes(b"old")
    build = [
        "build",
        "--package-id",
        "audit",
        "--version",
        "2",
        "--platform",
        "linux",
        "--runtime",
        "qt",
        "--payload",
        str(data),
        "--output-dir",
        str(output),
        "--integrity-manifest",
        str(inventory),
        "--key-file",
        str(key),
        "--key-id",
        "test",
    ]
    verify = ["verify", "--package-dir", str(output), "--key-file", str(key)]
    with patch.object(Path, "write_bytes", side_effect=OSError):
        assert update_package.main(build) != 0
    assert not output.exists()
    assert update_package.main(build) == 0
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    data.write_bytes(b"new")
    inventory.write_bytes(b'{"files": [1]}')
    write, rename = Path.write_bytes, Path.rename

    def short(path: Path, content: bytes) -> int:
        return write(path, content[:2] if path.name == fault + ".json" else content)

    def activate(path: Path, target: Path) -> Path:
        if path.name == "prepared":
            raise OSError("activation")
        return rename(path, target)

    faults: dict[str, AbstractContextManager[object]] = {
        "inventory": patch.object(Path, "write_bytes", short),
        "manifest": patch.object(Path, "write_bytes", short),
        "replace": patch.object(Path, "replace", side_effect=OSError),
        "cleanup": patch.object(tempfile.TemporaryDirectory, "cleanup", side_effect=OSError),
        "activate": patch.object(Path, "rename", activate),
        "copy": patch.object(
            update_package.shutil, "copy2", side_effect=lambda src, dst: dst.write_bytes(b"x")
        ),
    }
    with faults[fault]:
        assert update_package.main(build) != 0
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert update_package.main(verify) == 0
    stage = tmp_path / "snapshot"
    stage.mkdir()
    _snapshot_package(output, stage, b"synthetic-producer-key", "device")
    assert update_package.main(build) == 0
    assert (output / data.name).read_bytes() == b"new"
    assert update_package.main(verify) == 0
