"""Authenticated, staged publication for the native Qt offline update manager."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from bot_core.security.signing import verify_hmac_signature
from .archive_boundary import (
    MAX_ARCHIVE_BYTES,
    MAX_FILE_BYTES,
    MAX_MEMBERS,
    MAX_METADATA_READ,
    differential_base_reference,
    extract_update_archive,
    extract_update_zip,
    portable_path,
    portable_segment,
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
from .trusted_key import read_trusted_hmac_key


_STATE = ".installed-updates.json"
_HASHES = {"sha256": 64, "sha384": 96}
_BASE_FIELDS = ("baseId", "base_id", "baseVersion", "base_version")


@dataclass(frozen=True)
class _Artifact:
    path: Path
    kind: str
    base_fields: Mapping[str, object]


@dataclass(frozen=True)
class _Package:
    manifest: dict[str, object]
    root: Path
    package_id: str
    version: str
    artifacts: list[_Artifact]

    @property
    def identity(self) -> tuple[str, str]:
        return self.package_id, self.version

    @property
    def archive_stem(self) -> str:
        return f"{self.package_id}_{self.version}"


@contextmanager
def _open_regular(path: Path) -> Iterator[BinaryIO]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    initial = path.lstat()
    if not stat.S_ISREG(initial.st_mode) or getattr(initial, "st_file_attributes", 0) & 0x400:
        raise PublicationError("Niedozwolony typ pliku aktualizacji Qt")
    with os.fdopen(os.open(path, flags), "rb") as stream:
        actual = os.fstat(stream.fileno())
        if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(initial, actual):
            raise PublicationError("Zmieniono plik aktualizacji Qt podczas otwierania")
        yield stream


def _read_limited(path: Path) -> bytes:
    with _open_regular(path) as stream:
        raw = stream.read(MAX_METADATA_READ + 1)
    if len(raw) > MAX_METADATA_READ:
        raise PublicationError("Metadane aktualizacji Qt przekraczają limit")
    return raw


def _read_object(path: Path) -> dict[str, object]:
    document = json.loads(_read_limited(path))
    if not isinstance(document, dict):
        raise PublicationError("Metadane aktualizacji Qt muszą być obiektem JSON")
    return document


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PublicationError("Brak wymaganych metadanych aktualizacji Qt")
    return value


def _field(manifest: Mapping[str, object], name: str) -> object:
    metadata = manifest.get("metadata")
    nested = metadata.get(name) if isinstance(metadata, Mapping) else None
    root = manifest.get(name)
    if root is not None and nested is not None and root != nested:
        raise PublicationError("Sprzeczne metadane w podpisanym manifeście Qt")
    return root if root is not None else nested


def _authenticate(directory: Path, key: bytes) -> dict[str, object]:
    manifest = _read_object(directory / "manifest.json")
    embedded = manifest.pop("signature", None)
    if embedded is not None and not isinstance(embedded, (str, Mapping)):
        raise PublicationError("Nieprawidłowy podpis HMAC pakietu Qt")
    sidecar_path = directory / "manifest.sig"
    sidecar: object = None
    if os.path.lexists(sidecar_path):
        sidecar_doc = _read_object(sidecar_path)
        sidecar = sidecar_doc.get("signature", sidecar_doc)
    if isinstance(embedded, Mapping) and sidecar is not None and embedded != sidecar:
        raise PublicationError("Podpisy manifestu aktualizacji Qt są niespójne")
    signature = embedded if isinstance(embedded, Mapping) else sidecar
    if not isinstance(signature, Mapping):
        raise PublicationError("Pakiet Qt wymaga podpisu HMAC")
    algorithm, value = signature.get("algorithm"), signature.get("value")
    if (
        not isinstance(algorithm, str)
        or algorithm.upper() not in {"HMAC-SHA256", "HMAC-SHA384"}
        or not isinstance(value, str)
        or not value.isascii()
    ):
        raise PublicationError("Nieprawidłowy podpis HMAC pakietu Qt")

    candidates = [manifest]
    if isinstance(embedded, str) and sidecar is not None and "created_at" in manifest:
        # Older importers added a display timestamp to manifests with a null
        # or absent created_at. Only return a representation authenticated
        # by the original sidecar. The display-only value is never trusted.
        candidates.append({**manifest, "created_at": None})
        candidates.append({name: item for name, item in manifest.items() if name != "created_at"})
    for candidate in candidates:
        if verify_hmac_signature(candidate, signature, key=key, algorithm=algorithm):
            return candidate
    raise PublicationError("Nieprawidłowy podpis HMAC pakietu Qt")


def _snapshot_artifact(
    directory: Path, stage: Path, entry: Mapping[str, object], relative: Path, budget: int
) -> int:
    size = entry.get("size")
    if type(size) is not int or not 0 <= size <= min(MAX_FILE_BYTES, budget):
        raise PublicationError("Nieprawidłowy rozmiar artefaktu Qt")
    expected = {}
    for algorithm, length in _HASHES.items():
        if algorithm not in entry:
            continue
        value = entry[algorithm]
        if (
            not isinstance(value, str)
            or len(value) != length
            or any(char not in "0123456789abcdefABCDEF" for char in value)
        ):
            raise PublicationError("Nieprawidłowa suma kontrolna artefaktu Qt")
        expected[algorithm] = value.lower()
    if not expected:
        raise PublicationError("Brak podpisanej sumy kontrolnej artefaktu Qt")
    digests = {algorithm: hashlib.new(algorithm) for algorithm in expected}
    source = staged_member(directory, relative)
    destination = stage / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    remaining = size
    with _open_regular(source) as stream, destination.open("xb") as output:
        while chunk := stream.read(min(65536, remaining + 1)):
            if len(chunk) > remaining:
                raise PublicationError("Rozmiar artefaktu Qt różni się od podpisanego inwentarza")
            remaining -= len(chunk)
            for digest in digests.values():
                digest.update(chunk)
            output.write(chunk)
    if remaining or any(digests[name].hexdigest() != value for name, value in expected.items()):
        raise PublicationError("Artefakt Qt różni się od podpisanego inwentarza")
    return size


def _package_directory(root: Path, selected: Path) -> Path:
    selected = selected.expanduser().absolute()
    require_real_directory(selected)
    directory = selected.resolve(strict=True)
    if directory.parent != root or directory.name.startswith("."):
        raise PublicationError("Pakiet Qt musi należeć do skonfigurowanego katalogu pakietów")
    return directory


def _snapshot_package(directory: Path, stage: Path, key: bytes, fingerprint: str) -> _Package:
    manifest = _authenticate(directory, key)
    package_id = portable_segment(_text(manifest.get("id")))
    version = portable_segment(_text(manifest.get("version")))
    declared = _field(manifest, "fingerprint")
    if declared is not None and _text(declared).strip() != fingerprint:
        raise PublicationError("Pakiet Qt jest przypisany do innego urządzenia")

    entries = manifest.get("artifacts")
    if not isinstance(entries, list) or not entries or len(entries) > MAX_MEMBERS:
        raise PublicationError("Nieprawidłowy inwentarz artefaktów Qt")
    budget = MAX_ARCHIVE_BYTES
    names: set[str] = set()
    artifacts: list[_Artifact] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise PublicationError("Nieprawidłowy wpis inwentarza Qt")
        relative = portable_path(_text(entry.get("path")))
        name = relative.as_posix().casefold()
        if name in names or relative.parts[0].casefold() in {"manifest.json", "manifest.sig"}:
            raise PublicationError("Niejednoznaczna ścieżka artefaktu Qt")
        names.add(name)
        budget -= _snapshot_artifact(directory, stage, entry, relative, budget)
        kind = _text(entry.get("type", "diff" if name == "patch.tar" else "full")).lower()
        base_fields = {field: entry[field] for field in _BASE_FIELDS if field in entry}
        artifacts.append(_Artifact(relative, kind, base_fields))
    integrity = manifest.get("integrity_manifest")
    if integrity is not None:
        if not isinstance(integrity, Mapping):
            raise PublicationError("Nieprawidłowy manifest integralności Qt")
        relative = portable_path(_text(integrity.get("path")))
        content = _read_limited(staged_member(directory, relative))
        digest = hashlib.sha256(content).hexdigest()
        if digest != _text(integrity.get("sha256")).lower():
            raise PublicationError("Nieprawidłowa suma manifestu integralności Qt")
    return _Package(manifest, stage, package_id, version, artifacts)


def _full(package: _Package) -> _Artifact:
    available = [artifact for artifact in package.artifacts if artifact.kind == "full"]
    for artifact in available:
        if artifact.path.as_posix() == "payload.tar":
            return artifact
    if len(available) != 1:
        raise PublicationError("Pakiet Qt musi wskazywać jeden pełny artefakt")
    return available[0]


def _base_identity(artifact: _Artifact, package: _Package) -> tuple[str, str]:
    ids: set[str] = set()
    versions: set[str] = set()
    nested = package.manifest.get("metadata")
    metadata = nested if isinstance(nested, Mapping) else {}
    for name in _BASE_FIELDS:
        if (
            name in package.manifest
            and name in metadata
            and package.manifest[name] != metadata[name]
        ):
            raise PublicationError("Sprzeczne metadane w podpisanym manifeście Qt")
        for fields in (artifact.base_fields, package.manifest, metadata):
            if name not in fields:
                continue
            text = _text(fields[name])
            if name in {"baseVersion", "base_version"}:
                versions.add(portable_segment(text))
            elif "@" in text:
                package_id, version = differential_base_reference(text)
                ids.add(package_id)
                versions.add(version)
            else:
                ids.add(portable_segment(text))
    if len(ids) > 1 or len(versions) > 1:
        raise PublicationError("Sprzeczne wskazanie wersji bazowej aktualizacji Qt")
    if len(ids) != 1 or len(versions) != 1:
        raise PublicationError("Brak podpisanej tożsamości bazy Qt. Przygotuj ponownie łatkę.")
    return next(iter(ids)), next(iter(versions))


def _find_base(root: Path, identity: tuple[str, str], key: bytes) -> Path:
    candidates = []
    for count, child in enumerate(root.iterdir(), 1):
        if count > MAX_MEMBERS:
            raise PublicationError("Zbyt wiele katalogów pakietów aktualizacji Qt")
        if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
            continue
        try:
            require_real_directory(child)
            display = _read_object(child / "manifest.json")
            if (display.get("id"), display.get("version")) != identity:
                continue
            signed = _authenticate(child, key)
            if (signed.get("id"), signed.get("version")) == identity:
                candidates.append(child)
        except (OSError, ValueError, PublicationError):
            continue
    if len(candidates) != 1:
        raise PublicationError(
            "Brak jednoznacznego uwierzytelnionego pakietu bazowego aktualizacji Qt"
        )
    return candidates[0]


def _extract(archive: Path, destination: Path) -> None:
    with archive.open("rb") as stream:
        if zipfile.is_zipfile(stream):
            extract_update_zip(stream, destination)
            return
    destination.mkdir()
    extract_update_archive(archive, destination, allow_plain_tar=True)


def _patch_layout(
    merged: Path, patch: Path, base: _Package, package: _Package, artifact: _Artifact
) -> tuple[Path, Path, list[Path]]:
    removals = _field(package.manifest, "removals")
    producer_removals = _field(package.manifest, "deleted_files")
    if removals is not None and producer_removals is not None and removals != producer_removals:
        raise PublicationError("Sprzeczna lista usunięć w podpisanej łatce Qt")
    removals = removals if removals is not None else producer_removals
    if artifact.path.name == f"{package.package_id}-{package.version}-diff.tar.gz":
        # prepare_update_package wraps diff files under its staging basename.
        roots = list(patch.iterdir())
        if len(roots) != 1 or not roots[0].is_dir() or not roots[0].name.startswith("update_diff_"):
            raise PublicationError("Nieprawidłowy katalog główny podpisanej łatki Qt")
        patch = roots[0]
        if _full(base).path.name == f"{base.package_id}-{base.version}-full.tar.gz":
            roots = list(merged.iterdir())
            if len(roots) != 1 or not roots[0].is_dir():
                raise PublicationError("Nieprawidłowy katalog główny bazy aktualizacji Qt")
            merged = roots[0]
        deletions = patch / "deleted_files.json"
        if deletions.is_file():
            embedded = json.loads(_read_limited(deletions))
            if removals is not None and embedded != removals:
                raise PublicationError("Sprzeczna lista usunięć w podpisanej łatce Qt")
            removals = embedded
            deletions.unlink()
    elif artifact.path.parts[0] == "delta":
        metadata = patch / "delta.json"
        delta = _read_object(metadata)
        if (
            delta.get("base_version") != base.version
            or delta.get("target_version") != package.version
        ):
            raise PublicationError("Manifest łatki Qt wskazuje inne wersje")
        embedded = delta.get("removed_files")
        if removals is not None and removals != embedded:
            raise PublicationError("Sprzeczna lista usunięć w podpisanej łatce Qt")
        removals = embedded
        metadata.unlink()

    if removals is None:
        return merged, patch, []
    if isinstance(removals, str):
        removals = [removals]
    if not isinstance(removals, list) or len(removals) > MAX_MEMBERS:
        raise PublicationError("Nieprawidłowa lista usunięć w podpisanej łatce Qt")
    return merged, patch, [portable_path(_text(name)) for name in removals]


def _retain_base_archive(snapshot: Path, stored: Path) -> None:
    if not stored.exists():
        shutil.copy2(snapshot, stored)
        return
    with snapshot.open("rb") as expected, _open_regular(stored) as existing:
        if os.fstat(expected.fileno()).st_size == os.fstat(existing.fileno()).st_size:
            while chunk := expected.read(65536):
                if existing.read(len(chunk)) != chunk:
                    break
            else:
                if not existing.read(1):
                    return
    raise PublicationError("Istniejące archiwum bazy Qt różni się od zweryfikowanego pakietu")


def _publish_patch(
    change: StagedDirectory, base: _Package, package: _Package, artifact: _Artifact
) -> Path:
    base_archive = base.root / _full(base).path
    patch_archive = package.root / artifact.path
    merged, patch = change.workspace / "merged", change.workspace / "patch"
    _extract(base_archive, merged)
    _extract(patch_archive, patch)
    destination, patch, removals = _patch_layout(merged, patch, base, package, artifact)
    for path in sorted(patch.rglob("*"), key=lambda item: len(item.parts)):
        relative = path.relative_to(patch)
        if path.is_dir():
            directory = destination / relative
            require_real_directory(directory)
            directory.mkdir(parents=True, exist_ok=True)
        else:
            copy_overlay_file(path, destination, relative)
    for relative in removals:
        target = destination / relative
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
    output_name = Path(f"{package.archive_stem}.tar")
    base_store = staged_member(change.prepared, Path(f"{base.archive_stem}.tar"))
    if base_store.name.casefold() == output_name.name.casefold():
        raise PublicationError("Wynik łatki Qt koliduje z przechowywaną bazą")
    _retain_base_archive(base_archive, base_store)
    copy_overlay_file(patch_archive, change.prepared, Path(f"{package.archive_stem}.patch"))
    output = staged_member(change.prepared, output_name)
    with tarfile.open(output, "w") as archive:
        for path in sorted(merged.iterdir()):
            archive.add(path, arcname=path.name)
    return output_name


def _state(change: StagedDirectory, legacy: Path | None) -> list[dict[str, object]]:
    path = staged_member(change.prepared, Path(_STATE))
    if not os.path.lexists(path):
        if legacy is None or not os.path.lexists(legacy):
            return []
        path = legacy
    installed = _read_object(path).get("installed")
    if not isinstance(installed, list) or any(not isinstance(line, dict) for line in installed):
        raise PublicationError("Nieprawidłowy stan poprzednich aktualizacji Qt")
    return installed


def _write_state(change: StagedDirectory, installed: list[dict[str, object]]) -> None:
    data = json.dumps({"installed": installed}, ensure_ascii=False).encode("utf-8")
    if len(data) > MAX_METADATA_READ:
        raise PublicationError("Stan aktualizacji Qt przekracza limit rozmiaru")
    staged_member(change.prepared, Path(_STATE)).write_bytes(data)


def _prepare_install(change: StagedDirectory) -> None:
    if change.target.exists():
        shutil.copytree(change.target, change.prepared, symlinks=True)
    else:
        change.prepared.mkdir()


def install_qt_update(
    package_directory: Path,
    *,
    packages_root: Path,
    install_dir: Path,
    key_file: Path,
    fingerprint: str,
    expected_id: str,
    expected_version: str | None = None,
    tpm_evidence: Path | None = None,
    base_directory: Path | None = None,
    expected_base_id: str | None = None,
    expected_base_version: str | None = None,
    legacy_state_file: Path | None = None,
) -> None:
    """Authenticate and publish a full or differential offline update."""

    fingerprint = _text(fingerprint).strip()
    packages_root = packages_root.expanduser().resolve(strict=True)
    protected = [packages_root, install_dir, key_file]
    if legacy_state_file is not None:
        protected.append(legacy_state_file)
    if tpm_evidence is not None:
        protected.append(tpm_evidence)
    require_disjoint(protected)
    key = read_trusted_hmac_key(key_file)
    if tpm_evidence is not None and os.path.lexists(tpm_evidence):
        if not _read_limited(tpm_evidence).decode("utf-8").strip().startswith(fingerprint[:16]):
            raise PublicationError("Dowód TPM nie odpowiada fingerprintowi urządzenia")

    directory = _package_directory(packages_root, package_directory)
    with tempfile.TemporaryDirectory(prefix="verified-qt-update-") as temporary:
        snapshots = Path(temporary)
        package = _snapshot_package(directory, snapshots / "package", key, fingerprint)
        if package.package_id != expected_id or (
            expected_version is not None and package.version != expected_version
        ):
            raise PublicationError("Zweryfikowany pakiet Qt różni się od wybranej aktualizacji")
        patch = None
        base = None
        if (
            base_directory is not None
            or expected_base_id is not None
            or expected_base_version is not None
            or _field(package.manifest, "differential") is True
            or not any(artifact.kind == "full" for artifact in package.artifacts)
        ):
            explicit_base = None
            if base_directory is not None:
                explicit_base = _package_directory(packages_root, base_directory)
                base = _snapshot_package(explicit_base, snapshots / "base", key, fingerprint)

            matches = []
            for item in package.artifacts:
                if item.kind != "diff":
                    continue
                identity = _base_identity(item, package)
                if base is not None and base.identity != identity:
                    continue
                if expected_base_id is not None and expected_base_id != identity[0]:
                    continue
                if expected_base_version is not None and expected_base_version != identity[1]:
                    continue
                matches.append((item, identity))
            if len(matches) != 1:
                raise PublicationError("Brak jednoznacznej podpisanej łatki Qt dla wskazanej bazy")
            patch, identity = matches[0]
            base_path = _package_directory(packages_root, _find_base(packages_root, identity, key))
            if explicit_base is not None and base_path != explicit_base:
                raise PublicationError("Podpisana łatka Qt wymaga innej wersji bazowej")
            if base is None:
                base = _snapshot_package(base_path, snapshots / "base", key, fingerprint)
            if base.identity != identity:
                raise PublicationError("Podpisana łatka Qt wymaga innej wersji bazowej")

        protected.remove(install_dir)
        with stage_directories(
            [install_dir], protected=[*protected, snapshots], prefix=".qt-update-"
        ) as publication:
            change = publication.directories[0]
            _prepare_install(change)
            installed = _state(change, legacy_state_file)
            output = Path(f"{package.archive_stem}.tar")
            record: dict[str, object] = {
                "id": package.package_id,
                "version": package.version,
                "metadata": package.manifest,
                "installedAt": datetime.now(timezone.utc).isoformat(),
            }
            if patch is not None and base is not None:
                output = _publish_patch(change, base, package, patch)
                record["baseId"] = base.package_id
                record["baseVersion"] = base.version
                record["appliedAt"] = record["installedAt"]
            else:
                snapshot = package.root / _full(package).path
                _extract(snapshot, change.workspace / "validation")
                copy_overlay_file(snapshot, change.prepared, output)
            record["artifact"] = str(change.target / output)
            installed = [entry for entry in installed if entry.get("id") != package.package_id]
            _write_state(change, [*installed, record])
            publication.publish()


def remove_qt_update_record(
    package_id: str, *, install_dir: Path, key_file: Path, legacy_state_file: Path | None = None
) -> None:
    """Preserve the existing state-only removal action using the publication lock."""

    protected = [key_file]
    if legacy_state_file is not None:
        protected.append(legacy_state_file)
    for path in protected:
        require_disjoint([install_dir, path])
    read_trusted_hmac_key(key_file)
    with stage_directories([install_dir], protected=protected, prefix=".qt-update-") as publication:
        change = publication.directories[0]
        _prepare_install(change)
        installed = _state(change, legacy_state_file)
        updated = [entry for entry in installed if entry.get("id") != package_id]
        if len(updated) == len(installed):
            raise PublicationError("Pakiet Qt nie występuje w stanie instalacji")
        _write_state(change, updated)
        publication.publish()
