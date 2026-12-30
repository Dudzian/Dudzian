"""Minimal desktop updater used by the OEM installer."""

from __future__ import annotations

import hmac
import json
import shutil
import stat
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, BinaryIO

from bot_core.security.signing import build_hmac_signature
from core.update.archive_boundary import (
    MAX_ARCHIVE_BYTES,
    MAX_METADATA_READ,
    ArchiveBoundaryError,
    extract_update_zip,
)
from core.update.desktop_signature import desktop_update_payload
from core.update.publication import (
    PublicationError,
    require_disjoint,
    require_real_directory,
    stage_directories,
    staged_member,
    validate_tree,
)
from core.update.source_file import UpdateSourceError, open_update_source
from scripts._desktop_update_cli import DesktopUpdateParser, read_hmac_key_stdin


_MANIFEST_NAME = "update_manifest.json"


def _verify_signature(
    archive: IO[bytes], signature_path: Path, key: bytes, *, manifest: bytes
) -> None:
    calculated = build_hmac_signature(desktop_update_payload(archive, manifest), key=key)
    try:
        expected = _read_metadata(signature_path).decode("utf-8").strip()
    except UnicodeError:
        raise SystemExit("Updater signature verification failed") from None
    if not expected.isascii() or not hmac.compare_digest(calculated["value"], expected):
        raise SystemExit("Updater signature verification failed")


@contextmanager
def _open_source(path: Path) -> Iterator[BinaryIO]:
    try:
        with open_update_source(path) as source:
            yield source
    except (OSError, UpdateSourceError):
        raise SystemExit("Cannot read ordinary updater source file") from None


def _read_metadata(path: Path) -> bytes:
    with _open_source(path) as source:
        data = source.read(MAX_METADATA_READ + 1)
    if len(data) > MAX_METADATA_READ:
        raise SystemExit("Updater metadata exceeds the size limit")
    return data


def _extract(archive: IO[bytes], destination: Path) -> None:
    extract_update_zip(archive, destination, reserved=frozenset({_MANIFEST_NAME}))


def _overlay(source: Path, prepared: Path) -> None:
    for path in sorted(source.rglob("*"), key=lambda item: len(item.parts)):
        relative = path.relative_to(source)
        if path.is_dir():
            destination = prepared / relative
            require_real_directory(destination.parent)
            require_real_directory(destination)
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination = staged_member(prepared, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            existing_mode = (
                stat.S_IMODE(destination.stat().st_mode) if destination.exists() else None
            )
            shutil.copy2(path, destination)
            if existing_mode is not None and sys.platform != "win32":
                destination.chmod((existing_mode & 0o777) | (path.stat().st_mode & 0o111))


def _backup(target: Path, backup_dir: Path) -> None:
    # ZIP backups contain ordinary files only. Do not dereference operator links.
    validate_tree(target, allow_symlinks=False)
    backup_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".desktop-backup-", dir=backup_dir) as staging:
        archive = Path(shutil.make_archive(str(Path(staging) / "bot_shell_backup"), "zip", target))
        target_backup = backup_dir / archive.name
        try:
            with target_backup.open("xb"):
                pass
        except FileExistsError:
            with tempfile.NamedTemporaryFile(
                prefix="bot_shell_backup-", suffix=".zip", dir=backup_dir, delete=False
            ) as output:
                target_backup = Path(output.name)
        try:
            archive.replace(target_backup)
        except BaseException:
            target_backup.unlink(missing_ok=True)
            raise


def _load_manifest(manifest: bytes) -> dict[str, object]:
    try:
        payload = json.loads(manifest)
    except (ValueError, UnicodeError) as exc:
        raise SystemExit("Invalid updater manifest") from exc
    if not isinstance(payload, dict):
        raise SystemExit("Updater manifest must be a JSON object")
    return payload


def run(argv: list[str] | None = None) -> int:
    parser = DesktopUpdateParser(description="OEM desktop updater", allow_abbrev=False)
    parser.add_argument("--archive", required=True, help="Path to the update archive (zip)")
    parser.add_argument("--manifest", required=True, help="Path to the JSON manifest")
    parser.add_argument("--signature", required=True, help="Path to the signature file")
    parser.add_argument(
        "--key-stdin",
        action="store_true",
        required=True,
        help="Read the HMAC key from redirected stdin",
    )
    parser.add_argument("--target", required=True, help="Directory where files should be extracted")
    parser.add_argument("--backup", help="Optional directory for backups before update")
    args = parser.parse_args(argv)
    key = read_hmac_key_stdin()

    archive_path = Path(args.archive).expanduser()
    manifest_path = Path(args.manifest).expanduser()
    signature_path = Path(args.signature).expanduser()
    target_dir = Path(args.target).expanduser()

    backup_dir = Path(args.backup).expanduser() if args.backup else None
    sources = [archive_path, manifest_path, signature_path]
    if backup_dir is not None:
        require_real_directory(backup_dir)
        for path in sources:
            require_disjoint([backup_dir, path])
        backup_dir = backup_dir.resolve()

    manifest_bytes = _read_metadata(manifest_path)
    # Verify and extract the same private snapshot. Reopening the source after
    # verification would permit an archive replacement between those steps.
    with tempfile.TemporaryFile(mode="w+b") as snapshot:
        with _open_source(archive_path) as source:
            total = 0
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise SystemExit("Updater archive exceeds the size limit")
                snapshot.write(chunk)
        snapshot.seek(0)
        _verify_signature(snapshot, signature_path, key, manifest=manifest_bytes)
        manifest = _load_manifest(manifest_bytes)
        protected = sources + ([backup_dir] if backup_dir is not None else [])
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            protected.append(Path(sys.executable))
        try:
            with stage_directories(
                [target_dir], protected=protected, prefix=".desktop-update-"
            ) as publication:
                change = publication.directories[0]
                contents = change.workspace / "contents"
                _extract(snapshot, contents)
                if change.target.exists():
                    shutil.copytree(change.target, change.prepared, symlinks=True)
                else:
                    change.prepared.mkdir()
                _overlay(contents, change.prepared)
                manifest_output = staged_member(change.prepared, Path(_MANIFEST_NAME))
                manifest_output.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                if backup_dir is not None and change.target.exists():
                    _backup(change.target, backup_dir)
                publication.publish()
        except (ArchiveBoundaryError, PublicationError, zipfile.BadZipFile) as exc:
            raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    sys.exit(run())
