"""Synthetic negative tests for offline update archive boundaries."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
from pathlib import Path

import pytest

from bot_core.security.signing import build_hmac_signature
from core.update import archive_boundary
from core.update.installer import install_release_archive, verify_release_archive
from core.update.offline_updater import (
    OfflinePackageError,
    import_offline_package,
    verify_offline_package,
)


def _archive(
    path: Path, entries: list[tuple[str, bytes]], *, link: tuple[str, str, bytes] | None = None
) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in entries:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        if link is not None:
            name, target, kind = link
            member = tarfile.TarInfo(name)
            member.type = kind
            member.linkname = target
            archive.addfile(member)
    return path


@pytest.mark.parametrize("path", ["/", "..", ".", "C:", "folder//file"])
def test_portable_path_rejects_noncanonical_components(path: str) -> None:
    with pytest.raises(archive_boundary.ArchiveBoundaryError, match="Invalid update path"):
        archive_boundary.portable_path(path)


@pytest.mark.parametrize("field", ["id", "version"])
@pytest.mark.parametrize("value", ["folder/name", "name.", "name ", ""])
def test_package_metadata_must_be_one_portable_segment(
    tmp_path: Path, field: str, value: str
) -> None:
    manifest = {"id": "safe", "version": "v1", "artifacts": []}
    manifest[field] = value
    archive = _archive(tmp_path / "package.tgz", [("manifest.json", json.dumps(manifest).encode())])
    with pytest.raises(OfflinePackageError):
        import_offline_package(archive, tmp_path / "packages")


@pytest.mark.parametrize("install", [False, True])
def test_signed_release_refuses_unlisted_payload(tmp_path: Path, install: bool) -> None:
    key = b"SYNTHETIC-TEST-KEY"
    data = b"ALLOWED"
    manifest = {
        "version": "1",
        "artifacts": [
            {
                "path": "models/allowed",
                "size": len(data),
                "sha384": hashlib.sha384(data).hexdigest(),
            }
        ],
    }
    signature = {"signature": build_hmac_signature(manifest, key=key)}
    entries = [
        ("manifest.json", json.dumps(manifest).encode()),
        ("manifest.sig", json.dumps(signature).encode()),
        ("models/allowed", data),
        ("models/unlisted", b"UNLISTED"),
    ]
    archive = _archive(tmp_path / "release.tgz", entries)
    with pytest.raises(RuntimeError):
        if install:
            install_release_archive(archive, signing_key=key, models_target=tmp_path / "installed")
        else:
            verify_release_archive(archive, signing_key=key)
    assert not (tmp_path / "installed").exists()


@pytest.mark.parametrize("path", ["models//file", "name.", "name ", ""])
def test_release_refuses_noncanonical_manifest_paths(tmp_path: Path, path: str) -> None:
    manifest = {
        "version": "1",
        "artifacts": [{"path": path, "size": 0, "sha384": hashlib.sha384(b"").hexdigest()}],
    }
    archive = _archive(tmp_path / "release.tgz", [("manifest.json", json.dumps(manifest).encode())])
    with pytest.raises(RuntimeError):
        verify_release_archive(archive)


@pytest.mark.parametrize("verify", [verify_offline_package, verify_release_archive])
@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE])
def test_non_regular_members_are_refused_before_manifest_reads(
    tmp_path: Path, verify, kind: bytes
) -> None:
    manifest = {"id": "safe", "version": "1", "artifacts": []}
    archive = _archive(
        tmp_path / "nonregular.tgz",
        [("manifest.json", json.dumps(manifest).encode())],
        link=("link", "manifest.json", kind),
    )
    with pytest.raises((OfflinePackageError, RuntimeError), match="[Rr]ozpakować"):
        verify(archive)


@pytest.mark.parametrize("name", ["a:b", "a\\b", "CON", "file.", "file ", "a//b"])
def test_portable_member_paths_refused(tmp_path: Path, name: str) -> None:
    archive = _archive(tmp_path / "paths.tgz", [(name, b"DATA")])
    with pytest.raises(OfflinePackageError, match="rozpakować"):
        verify_offline_package(archive)


@pytest.mark.parametrize(
    "names", [("same", "same"), ("same", "SAME"), ("file", "file/child"), ("file/child", "file")]
)
def test_duplicate_or_conflicting_members_refused(tmp_path: Path, names: tuple[str, str]) -> None:
    archive = _archive(tmp_path / "duplicate.tgz", [(name, b"DATA") for name in names])
    with pytest.raises(OfflinePackageError, match="rozpakować"):
        verify_offline_package(archive)


@pytest.mark.parametrize(
    "limit", ["MAX_MEMBERS", "MAX_FILE_BYTES", "MAX_ARCHIVE_BYTES", "MAX_METADATA_READ"]
)
def test_archive_resource_limits_refuse_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    archive = _archive(tmp_path / "limit.tgz", [("first", b"1234"), ("second", b"1234")])
    monkeypatch.setattr(archive_boundary, limit, 1)
    with pytest.raises(OfflinePackageError, match="rozpakować"):
        verify_offline_package(archive)
    assert not list(tmp_path.glob("offline_package_*"))


def test_existing_package_symlink_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_text("UNCHANGED")
    packages = tmp_path / "packages"
    packages.mkdir()
    link = packages / "safe-v1"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == link)
    manifest = {"id": "safe", "version": "v1", "artifacts": []}
    archive = _archive(tmp_path / "package.tgz", [("manifest.json", json.dumps(manifest).encode())])
    with pytest.raises(OfflinePackageError, match="katalog docelowy"):
        import_offline_package(archive, packages)
    assert (outside / "sentinel").read_text() == "UNCHANGED"
    assert not link.exists()


@pytest.mark.parametrize("artifact", ["manifest.json", "manifest.sig", "payload", "PAYLOAD"])
def test_package_manifest_artifact_inventory_rejects_duplicates(
    tmp_path: Path, artifact: str
) -> None:
    data = b"DATA"
    entry = {"path": "payload", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    extra = dict(entry, path=artifact)
    manifest = {"id": "safe", "version": "1", "artifacts": [entry, extra]}
    archive = _archive(
        tmp_path / "inventory.tgz",
        [("manifest.json", json.dumps(manifest).encode()), ("payload", data)],
    )
    with pytest.raises(OfflinePackageError, match="[Ii]nwentarz"):
        verify_offline_package(archive)


def test_oversized_pax_metadata_refused_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "metadata.tgz"
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as bundle:
        member = tarfile.TarInfo("file")
        member.pax_headers = {"comment": "X" * 2048}
        bundle.addfile(member, io.BytesIO(b""))
    monkeypatch.setattr(archive_boundary, "MAX_METADATA_READ", 1024)
    with pytest.raises(OfflinePackageError, match="rozpakować"):
        verify_offline_package(archive)


@pytest.mark.parametrize("value", [None, [], "list", {"version": "1", "artifacts": None}])
def test_malformed_release_manifest_fails_closed(tmp_path: Path, value: object) -> None:
    archive = _archive(tmp_path / "malformed.tgz", [("manifest.json", json.dumps(value).encode())])
    with pytest.raises(RuntimeError):
        install_release_archive(archive, models_target=tmp_path / "installed")
    assert not (tmp_path / "installed").exists()


def test_manifest_json_has_separate_size_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive(tmp_path / "manifest-limit.tgz", [("manifest.json", b" " * 2048)])
    monkeypatch.setattr(archive_boundary, "MAX_METADATA_READ", 1024)
    with pytest.raises(OfflinePackageError, match="rozpakować"):
        verify_offline_package(archive)


@pytest.mark.parametrize(
    ("counter", "limit"),
    [("_header_depth", "MAX_METADATA_DEPTH"), ("_header_count", "MAX_MEMBERS")],
)
def test_metadata_budget_is_checked_before_dispatch(
    tmp_path: Path, counter: str, limit: str
) -> None:
    archive = _archive(tmp_path / "ordinary.tgz", [("regular", b"DATA")])
    with archive_boundary._BoundedTarFile.open(archive, "r:gz") as parsed:
        setattr(parsed, counter, getattr(archive_boundary, limit))
        depth = parsed._header_depth
        with pytest.raises(archive_boundary.ArchiveBoundaryError, match="metadata chain"):
            archive_boundary._BoundedTarInfo("regular")._proc_member(parsed)
        assert parsed._header_depth == depth


@pytest.mark.parametrize("verify", [verify_offline_package, verify_release_archive])
@pytest.mark.parametrize("failure", [RecursionError, KeyboardInterrupt])
def test_unexpected_parser_failure_or_interrupt_always_cleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verify, failure
) -> None:
    from core.update import installer, offline_updater

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    archive = tmp_path / "failure.tgz"
    archive.write_bytes(b"synthetic")

    def fail_after_write(source, destination):
        (destination / "partial").write_bytes(b"PARTIAL")
        raise failure("synthetic parser failure")

    monkeypatch.setattr(installer, "extract_update_archive", fail_after_write)
    monkeypatch.setattr(offline_updater, "extract_update_archive", fail_after_write)
    expected = (
        KeyboardInterrupt if failure is KeyboardInterrupt else (OfflinePackageError, RuntimeError)
    )
    with pytest.raises(expected):
        verify(archive)
    assert not list(tmp_path.glob("offline_*"))
