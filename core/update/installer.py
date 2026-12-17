"""Obsługa paczek offline z modelami i strategiami."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from bot_core.security.signing import (
    build_hmac_signature,
    canonical_json_bytes,
    verify_hmac_signature,
)
from .archive_boundary import (
    MAX_METADATA_READ,
    ArchiveBoundaryError,
    extract_update_archive,
    portable_path,
    require_inventory,
)

from .publication import (
    PublicationError,
    StagedDirectory,
    copy_overlay_file,
    require_disjoint,
    require_real_directory,
    stage_directories,
    staged_member,
)


_INVENTORY = ".offline-release-inventory.json"
_RECEIPT_SCHEMA = "offline-release-installation-v1"
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InstalledInventory:
    release_digest: str
    artifacts: Mapping[Path, str]


@dataclass(slots=True)
class ReleaseArtifact:
    """Opis pojedynczego artefaktu aktualizacji."""

    relative_path: Path
    absolute_path: Path
    size: int
    sha384: str


def _hash_file(path: Path) -> str:
    digest = hashlib.sha384()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gather_artifacts(sources: Mapping[str, Path]) -> list[ReleaseArtifact]:
    artifacts: list[ReleaseArtifact] = []
    for prefix, directory in sources.items():
        directory = directory.expanduser()
        if not directory.exists():
            continue
        for file_path in sorted(directory.rglob("*")):
            if not file_path.is_file():
                continue
            relative = Path(prefix) / file_path.relative_to(directory)
            if relative.parts[1].casefold() == _INVENTORY:
                continue
            artifacts.append(
                ReleaseArtifact(
                    relative_path=relative,
                    absolute_path=file_path,
                    size=file_path.stat().st_size,
                    sha384=_hash_file(file_path),
                )
            )
    return artifacts


def _build_manifest(version: str, artifacts: Iterable[ReleaseArtifact]) -> dict[str, Any]:
    artifact_entries = [
        {
            "path": artifact.relative_path.as_posix(),
            "sha384": artifact.sha384,
            "size": artifact.size,
        }
        for artifact in artifacts
    ]
    generated = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return {"version": version, "generated_at": generated, "artifacts": artifact_entries}


def _write_manifest(manifest_path: Path, manifest: Mapping[str, Any]) -> None:
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_signature(
    manifest: Mapping[str, Any], signature_path: Path, *, key: bytes, key_id: str | None
) -> None:
    signature = build_hmac_signature(manifest, key=key, key_id=key_id)
    payload = (
        json.dumps({"signature": signature}, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    signature_path.write_text(payload, encoding="utf-8")


def create_release_archive(
    *,
    version: str,
    output_path: Path,
    models_dir: Path | None,
    strategies_dir: Path | None,
    signing_key: bytes | None = None,
    signing_key_id: str | None = None,
) -> Path:
    """Tworzy archiwum offline z modelami i strategiami."""

    sources: dict[str, Path] = {}
    if models_dir is not None:
        sources["models"] = Path(models_dir)
    if strategies_dir is not None:
        sources["strategies"] = Path(strategies_dir)
    artifacts = _gather_artifacts(sources)
    manifest = _build_manifest(version, artifacts)

    staging_dir = Path(tempfile.mkdtemp(prefix="offline_release_"))
    try:
        for artifact in artifacts:
            destination = staging_dir / artifact.relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact.absolute_path, destination)
        _write_manifest(staging_dir / "manifest.json", manifest)
        if signing_key is not None:
            _write_signature(
                manifest, staging_dir / "manifest.sig", key=signing_key, key_id=signing_key_id
            )

        output_path = output_path.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output_path, "w:gz") as archive:
            for item in sorted(staging_dir.iterdir()):
                archive.add(item, arcname=item.name)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    return output_path


def _extract_archive(archive_path: Path) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="offline_release_extract_"))
    completed = False
    try:
        extract_update_archive(archive_path, temp_dir)
        completed = True
    except Exception as exc:
        raise RuntimeError(f"Nie można rozpakować archiwum {archive_path}: {exc}") from exc
    finally:
        if not completed:
            shutil.rmtree(temp_dir, ignore_errors=True)
    return temp_dir


def _load_manifest(extracted: Path) -> Mapping[str, Any]:
    manifest_path = extracted / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("Archiwum nie zawiera manifest.json")
    try:
        payload: object = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("Manifest powinien być obiektem JSON")
        return payload
    except json.JSONDecodeError as exc:
        raise RuntimeError("Manifest zawiera niepoprawny JSON") from exc


def _load_signature(extracted: Path) -> Mapping[str, Any] | None:
    signature_path = extracted / "manifest.sig"
    if not signature_path.exists():
        return None
    try:
        payload: object = json.loads(signature_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("Podpis powinien być obiektem JSON")
        return payload
    except json.JSONDecodeError as exc:
        raise RuntimeError("Podpis manifestu zawiera niepoprawny JSON") from exc


def _verify_extracted_release(extracted: Path, signing_key: bytes | None) -> Mapping[str, Any]:
    manifest = _load_manifest(extracted)
    if not isinstance(manifest, Mapping):
        raise RuntimeError("Manifest powinien być obiektem JSON")
    version_value = manifest.get("version")
    if not isinstance(version_value, str) or not version_value.strip():
        raise RuntimeError("Manifest zawiera niepoprawną wersję release'u")
    signature_doc = _load_signature(extracted)
    if signing_key is not None:
        if not isinstance(signature_doc, Mapping):
            raise RuntimeError("Brakuje poprawnego pliku manifest.sig")
        signature = signature_doc.get("signature")
        value = signature.get("value") if isinstance(signature, Mapping) else None
        if (
            not isinstance(signature, Mapping)
            or not isinstance(value, str)
            or not value.isascii()
            or not verify_hmac_signature(manifest, signature, key=signing_key)
        ):
            raise RuntimeError("Podpis HMAC manifestu jest niepoprawny")
    entries = manifest.get("artifacts")
    if not isinstance(entries, list):
        raise RuntimeError("Manifest musi zawierać listę artefaktów")
    paths: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise RuntimeError("Manifest zawiera uszkodzone wpisy artefaktów")
        path_value = entry.get("path")
        hash_value = entry.get("sha384")
        size_value = entry.get("size")
        if not isinstance(path_value, str):
            raise RuntimeError("Manifest zawiera niepoprawną ścieżkę")
        try:
            relative = portable_path(path_value)
        except ArchiveBoundaryError as exc:
            raise RuntimeError("Manifest zawiera niedozwoloną ścieżkę") from exc
        if (
            relative.parts[0] not in {"models", "strategies"}
            or len(relative.parts) < 2
            or relative.parts[1].casefold() == _INVENTORY
        ):
            raise RuntimeError("Nieobsługiwany artefakt release'u")
        if (
            type(size_value) is not int
            or size_value < 0
            or not isinstance(hash_value, str)
            or len(hash_value) != 96
            or any(char not in "0123456789abcdefABCDEF" for char in hash_value)
        ):
            raise RuntimeError("Manifest zawiera niepoprawny rozmiar lub hash")
        artifact = extracted / relative
        if (
            not artifact.is_file()
            or artifact.stat().st_size != size_value
            or _hash_file(artifact) != hash_value.lower()
        ):
            raise RuntimeError("Integralność artefaktu jest niepoprawna")
        paths.append(path_value)
    try:
        require_inventory(extracted, paths)
    except ArchiveBoundaryError as exc:
        raise RuntimeError("Inwentarz release'u nie zgadza się z manifestem") from exc
    return manifest


def verify_release_archive(
    archive_path: Path,
    *,
    signing_key: bytes | None = None,
) -> Mapping[str, Any]:
    """Sprawdza inwentarz i sumy; potwierdza autentyczność tylko z kluczem HMAC."""

    extracted = _extract_archive(archive_path.expanduser())
    try:
        return _verify_extracted_release(extracted, signing_key)
    finally:
        shutil.rmtree(extracted, ignore_errors=True)


def _release_inventory(manifest: Mapping[str, Any]) -> dict[str, dict[Path, str]]:
    inventory: dict[str, dict[Path, str]] = {"models": {}, "strategies": {}}
    for artifact in manifest["artifacts"]:
        path = portable_path(artifact["path"])
        inventory[path.parts[0]][Path(*path.parts[1:])] = artifact["sha384"].lower()
    return inventory


def _installation_scope(target: Path, directory: Path, category: str) -> dict[str, object]:
    info = directory.stat()
    if not info.st_ino:
        raise PublicationError(f"Brak tożsamości katalogu wydania: {target}")
    return {
        "target": str(target),
        "category": category,
        "device": info.st_dev,
        "directory": info.st_ino,
    }


def _is_digest(value: object, size: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == size
        and all(char in "0123456789abcdef" for char in value)
    )


def _read_installed_inventory(
    change: StagedDirectory, category: str, signing_key: bytes
) -> _InstalledInventory | None:
    receipt = staged_member(change.target, Path(_INVENTORY))
    if not receipt.exists():
        return None
    with receipt.open("rb") as source:
        data = source.read(MAX_METADATA_READ + 1)
    try:
        if len(data) > MAX_METADATA_READ:
            raise ValueError
        envelope = json.loads(data)
        if not isinstance(envelope, dict):
            raise ValueError
        payload = envelope.get("installation")
        signature = envelope.get("signature")
        if (
            not isinstance(payload, dict)
            or not isinstance(signature, dict)
            or not isinstance(signature.get("value"), str)
            or not signature["value"].isascii()
            or payload.get("schema") != _RECEIPT_SCHEMA
            or payload.get("scope") != _installation_scope(change.target, change.target, category)
            or not verify_hmac_signature(payload, signature, key=signing_key)
        ):
            raise ValueError
        release_digest = payload.get("release_sha256")
        entries = payload.get("artifacts")
        if not isinstance(release_digest, str) or not _is_digest(release_digest, 64):
            raise ValueError
        if not isinstance(entries, dict):
            raise ValueError
        inventory: dict[Path, str] = {}
        for name, digest in entries.items():
            path = portable_path(name)
            if path.parts[0].casefold() == _INVENTORY or not _is_digest(digest, 96):
                raise ValueError
            inventory[path] = digest
        return _InstalledInventory(release_digest, inventory)
    except (ValueError, RecursionError):
        _LOG.warning("Pominięto niewiarygodną ewidencję wydania w %s", change.target)
        return None


def _stage_release_directory(
    change: StagedDirectory,
    extracted: Path,
    category: str,
    current: _InstalledInventory,
    explicit_previous: _InstalledInventory | None,
    signing_key: bytes,
) -> None:
    installed = _read_installed_inventory(change, category, signing_key)
    if installed is not None and explicit_previous is not None and installed != explicit_previous:
        raise PublicationError(f"Poprzednie wydanie jest sprzeczne z ewidencją: {change.target}")
    previous_inventory = installed or explicit_previous
    previous = previous_inventory.artifacts if previous_inventory is not None else {}
    if change.target.exists():
        shutil.copytree(change.target, change.prepared, symlinks=True)
    else:
        change.prepared.mkdir()
    artifacts = current.artifacts
    new_names = {path.as_posix().casefold() for path in artifacts}
    for relative, digest in previous.items():
        if relative.as_posix().casefold() in new_names:
            continue
        old = staged_member(change.prepared, relative)
        if old.is_file() and _hash_file(old) == digest:
            old.unlink()
            for parent in old.parents:
                if parent == change.prepared or any(parent.iterdir()):
                    break
                parent.rmdir()

    for relative in artifacts:
        copy_overlay_file(extracted / relative, change.prepared, relative)
    payload = {
        "schema": _RECEIPT_SCHEMA,
        "scope": _installation_scope(change.target, change.prepared, category),
        "release_sha256": current.release_digest,
        "artifacts": {path.as_posix(): digest for path, digest in artifacts.items()},
    }
    receipt = {"installation": payload, "signature": build_hmac_signature(payload, key=signing_key)}
    data = canonical_json_bytes(receipt)
    if len(data) > MAX_METADATA_READ:
        raise PublicationError("Ewidencja release'u przekracza limit rozmiaru")
    staged_member(change.prepared, Path(_INVENTORY)).write_bytes(data)


def install_release_archive(
    archive_path: Path,
    *,
    signing_key: bytes | None = None,
    models_target: Path | None = None,
    strategies_target: Path | None = None,
    backup_dir: Path | None = None,
    previous_release: Path | None = None,
) -> Mapping[str, Any]:
    """Install signed release artifacts, retaining unrelated operator files.

    Supplying previous_release attests that the operator installed that exact
    release in the selected targets. Its signature alone does not establish that fact.
    """
    if not signing_key:
        raise RuntimeError("Instalacja release'u wymaga klucza HMAC")

    archive_path = archive_path.expanduser()
    extracted = _extract_archive(archive_path)
    try:
        manifest = _verify_extracted_release(extracted, signing_key)
        inventory = _release_inventory(manifest)
        release_digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
        previous_manifest = (
            verify_release_archive(previous_release, signing_key=signing_key)
            if previous_release is not None
            else None
        )
        explicit = {}
        if previous_manifest is not None:
            previous_digest = hashlib.sha256(canonical_json_bytes(previous_manifest)).hexdigest()
            explicit = {
                category: _InstalledInventory(previous_digest, artifacts)
                for category, artifacts in _release_inventory(previous_manifest).items()
            }
        configured = {
            name: path
            for name, path in {"models": models_target, "strategies": strategies_target}.items()
            if path is not None
        }
        selected = [(name, path) for name, path in configured.items() if inventory[name]]
        protected = [archive_path, extracted]
        if previous_release is not None:
            protected.append(previous_release)
        require_disjoint(list(configured.values()))
        if backup_dir is not None:
            backup_dir = backup_dir.expanduser()
            require_real_directory(backup_dir)
            for path in (*configured.values(), *protected):
                require_disjoint([backup_dir, path])
            backup_dir = backup_dir.resolve()

        backups: list[tuple[str, str]] = []
        with stage_directories(
            [path for _, path in selected],
            protected=protected + ([backup_dir] if backup_dir is not None else []),
            prefix=".offline-release-",
        ) as publication:
            for (name, _), change in zip(selected, publication.directories, strict=True):
                _stage_release_directory(
                    change,
                    extracted / name,
                    name,
                    _InstalledInventory(release_digest, inventory[name]),
                    explicit.get(name),
                    signing_key,
                )
            if backup_dir is not None:
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                for (name, _), change in zip(selected, publication.directories, strict=True):
                    if change.target.exists():
                        backup_dir.mkdir(parents=True, exist_ok=True)
                        backup = Path(
                            tempfile.mkdtemp(prefix=f"{name}-{timestamp}-", dir=backup_dir)
                        )
                        try:
                            shutil.copytree(
                                change.target, backup, dirs_exist_ok=True, symlinks=True
                            )
                        except BaseException:
                            shutil.rmtree(backup, ignore_errors=True)
                            raise
                        backups.append((name, str(backup)))
            result = {
                "version": manifest.get("version"),
                "generated_at": manifest.get("generated_at"),
                "installed_models": models_target is not None and bool(inventory["models"]),
                "installed_strategies": strategies_target is not None
                and bool(inventory["strategies"]),
                "backups": backups,
            }
            publication.publish()
            return result
    finally:
        shutil.rmtree(extracted, ignore_errors=True)


__all__ = [
    "create_release_archive",
    "verify_release_archive",
    "install_release_archive",
]
