"""A failed offline package replacement must retain its previous contents."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from bot_core.security.signing import build_hmac_signature
from core.update.offline_updater import OfflinePackageError, import_offline_package


_KEY = b"SYNTHETIC-IMPORT-KEY"


def _package(path: Path, data: bytes, **metadata: object) -> Path:
    manifest = {
        "id": "safe",
        "version": "v1",
        "artifacts": [
            {"path": "payload", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        ],
        **metadata,
    }
    signature = build_hmac_signature(manifest, key=_KEY)
    entries = {
        "manifest.json": json.dumps(manifest).encode(),
        "manifest.sig": json.dumps(signature).encode(),
        "payload": data,
    }
    with tarfile.open(path, "w:gz") as bundle:
        for name, content in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    return path


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"fingerprint": None},
        {"fingerprint": ""},
        {"fingerprint": "  "},
        {"fingerprint": 123},
        {"fingerprint": "different"},
    ],
)
def test_configured_fingerprint_must_match(tmp_path: Path, fields: dict[str, object]) -> None:
    archive = _package(tmp_path / "new.tgz", b"CONTENT", **fields)
    destination = tmp_path / "packages"
    with pytest.raises(OfflinePackageError, match="fingerprint"):
        import_offline_package(archive, destination, hmac_key=_KEY, expected_fingerprint="device")
    assert not destination.exists()


@pytest.mark.parametrize(
    ("expected", "fields"), [(" device ", {"fingerprint": "device"}), (None, {})]
)
def test_fingerprint_matching_and_device_independent_packages(
    tmp_path: Path, expected: str | None, fields: dict[str, object]
) -> None:
    archive = _package(tmp_path / "new.tgz", b"CONTENT", **fields)
    result = import_offline_package(
        archive, tmp_path / "packages", hmac_key=_KEY, expected_fingerprint=expected
    )
    assert result.manifest.fingerprint == fields.get("fingerprint")


def _existing(tmp_path: Path) -> tuple[Path, bytes, Path]:
    packages = tmp_path / "packages"
    result = import_offline_package(
        _package(tmp_path / "old.tgz", b"PREVIOUS"), packages, hmac_key=_KEY
    )
    old_manifest = (result.target_directory / "manifest.json").read_bytes()
    return packages, old_manifest, _package(tmp_path / "new.tgz", b"REPLACEMENT")


def _previous_unchanged(packages: Path, old_manifest: bytes) -> None:
    assert (packages / "safe-v1" / "payload").read_bytes() == b"PREVIOUS"
    assert (packages / "safe-v1" / "manifest.json").read_bytes() == old_manifest
    assert not list(packages.glob(".offline-import-*"))


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_failed_candidate_copy_preserves_old_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure
) -> None:
    packages, manifest, archive = _existing(tmp_path)

    def fail_copy(*args, **kwargs):
        raise failure("synthetic copy failure")

    monkeypatch.setattr(shutil, "copy2", fail_copy)
    with pytest.raises(failure):
        import_offline_package(archive, packages, hmac_key=_KEY)
    _previous_unchanged(packages, manifest)


@pytest.mark.parametrize("fail_name", ["prepared", "safe-v1"])
def test_directory_rename_failure_restores_previous_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_name: str
) -> None:
    packages, manifest, archive = _existing(tmp_path)
    replace = Path.rename

    def fail_rename(source: Path, target: Path) -> Path:
        if source.name == fail_name:
            raise OSError("synthetic directory rename failure")
        return replace(source, target)

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError):
        import_offline_package(archive, packages, hmac_key=_KEY)
    _previous_unchanged(packages, manifest)


def test_failed_rollback_preserves_private_recovery_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages, manifest, archive = _existing(tmp_path)
    replace = Path.rename

    def fail_install_and_restore(source: Path, target: Path) -> Path:
        if source.name in {"prepared", "previous"}:
            raise OSError("synthetic unavailable destination")
        return replace(source, target)

    monkeypatch.setattr(Path, "rename", fail_install_and_restore)
    with pytest.raises(OfflinePackageError, match="przywrócić|odzysk"):
        import_offline_package(archive, packages, hmac_key=_KEY)
    recoveries = list(packages.glob(".offline-import-*/previous"))
    assert len(recoveries) == 1
    assert (recoveries[0] / "payload").read_bytes() == b"PREVIOUS"
    assert (recoveries[0] / "manifest.json").read_bytes() == manifest


def test_failed_new_import_never_exposes_partial_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "packages"
    archive = _package(tmp_path / "new.tgz", b"REPLACEMENT")

    def fail_copy(*args, **kwargs):
        raise OSError("synthetic copy failure")

    monkeypatch.setattr(shutil, "copy2", fail_copy)
    with pytest.raises(OSError):
        import_offline_package(archive, packages, hmac_key=_KEY)
    assert not (packages / "safe-v1").exists()
    assert not list(packages.glob(".offline-import-*"))


def test_replacement_returns_committed_paths_and_removes_staging(tmp_path: Path) -> None:
    packages, _, archive = _existing(tmp_path)
    result = import_offline_package(archive, packages, hmac_key=_KEY)
    assert result.target_directory == packages / "safe-v1"
    assert result.artifacts["payload"] == result.target_directory / "payload"
    assert result.artifacts["payload"].read_bytes() == b"REPLACEMENT"
    assert not list(packages.glob(".offline-import-*"))


def test_manifest_write_failure_preserves_previous_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages, manifest, archive = _existing(tmp_path)
    write = Path.write_text

    def fail_manifest(path: Path, *args, **kwargs):
        if path.name == "manifest.json" and path.parent.name == "prepared":
            raise OSError("synthetic manifest write failure")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_manifest)
    with pytest.raises(OSError):
        import_offline_package(archive, packages, hmac_key=_KEY)
    _previous_unchanged(packages, manifest)


def test_interrupt_after_completed_rename_restores_previous_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages, manifest, archive = _existing(tmp_path)
    replace = Path.rename

    def interrupt_after_rename(source: Path, target: Path) -> Path:
        result = replace(source, target)
        if source.name == "prepared":
            raise KeyboardInterrupt("synthetic delivered interrupt")
        return result

    monkeypatch.setattr(Path, "rename", interrupt_after_rename)
    with pytest.raises(KeyboardInterrupt):
        import_offline_package(archive, packages, hmac_key=_KEY)
    _previous_unchanged(packages, manifest)


def test_existing_non_directory_target_is_preserved(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    packages.mkdir()
    target = packages / "safe-v1"
    target.write_bytes(b"PREVIOUS-FILE")
    archive = _package(tmp_path / "new.tgz", b"REPLACEMENT")
    with pytest.raises(OfflinePackageError, match="nie jest katalogiem"):
        import_offline_package(archive, packages, hmac_key=_KEY)
    assert target.read_bytes() == b"PREVIOUS-FILE"


def _pause_before_import_publish(archive, destination, ready, proceed) -> None:
    rename = Path.rename

    def pause(source, target):
        if source.name == "prepared":
            ready.set()
            if not proceed.wait(20):
                raise TimeoutError("parent did not release test barrier")
        return rename(source, target)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(Path, "rename", pause)
        import_offline_package(archive, destination, hmac_key=_KEY)


def test_import_serializes_independent_processes_via_parent_alias(tmp_path: Path) -> None:
    import multiprocessing

    packages = tmp_path / "packages"
    packages.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(packages, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    first = _package(tmp_path / "first.tgz", b"FIRST")
    second = _package(tmp_path / "second.tgz", b"SECOND")
    ctx = multiprocessing.get_context("spawn")
    ready, proceed = ctx.Event(), ctx.Event()
    worker = ctx.Process(
        target=_pause_before_import_publish, args=(first, packages, ready, proceed)
    )
    worker.start()
    try:
        assert ready.wait(20), f"child did not reach publication: {worker.exitcode}"
        with pytest.raises(OfflinePackageError, match="blokady"):
            import_offline_package(second, alias, hmac_key=_KEY)
        assert not (packages / "safe-v1").exists()
    finally:
        proceed.set()
        worker.join(20)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
    assert worker.exitcode == 0
    assert (packages / "safe-v1" / "payload").read_bytes() == b"FIRST"
    result = import_offline_package(second, alias, hmac_key=_KEY)
    assert result.artifacts["payload"].read_bytes() == b"SECOND"


def _hold_prepublication_lock(target, ready, stop) -> None:
    from core.update.publication import stage_directories

    with stage_directories([target], prefix=".offline-import-"):
        ready.set()
        stop.wait(30)


def test_os_releases_update_lock_when_process_is_terminated(tmp_path: Path) -> None:
    import multiprocessing

    packages = tmp_path / "packages"
    archive = _package(tmp_path / "ready.tgz", b"NEXT")
    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_hold_prepublication_lock, args=(packages / "safe-v1", ready, stop))
    worker.start()
    try:
        assert ready.wait(20)
        with pytest.raises(OfflinePackageError, match="blokady"):
            import_offline_package(archive, packages, hmac_key=_KEY)
    finally:
        worker.terminate()
        worker.join(10)
    assert not worker.is_alive()
    result = import_offline_package(archive, packages, hmac_key=_KEY)
    assert result.artifacts["payload"].read_bytes() == b"NEXT"


def test_import_refuses_package_inside_replaced_target(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    target = packages / "safe-v1"
    target.mkdir(parents=True)
    archive = _package(target / "source.tgz", b"NEW")
    before = archive.read_bytes()
    with pytest.raises(OfflinePackageError, match="nakładają"):
        import_offline_package(archive, packages, hmac_key=_KEY)
    assert archive.read_bytes() == before
