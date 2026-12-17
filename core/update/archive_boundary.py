"""Bounded, portable regular-file extraction for untrusted offline updates."""

from __future__ import annotations

import gzip
import io
import re
import shutil
import stat
import sys
import tarfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import IO, cast


class ArchiveBoundaryError(ValueError):
    """An update cannot be safely represented in the staging directory."""


MAX_MEMBERS = 10_000
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
MAX_METADATA_READ = 1024 * 1024
MAX_METADATA_DEPTH = 32
_RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.IGNORECASE)


def portable_path(value: str) -> Path:
    """Accept one canonical relative path on both POSIX and Windows."""

    if not isinstance(value, str) or not value or len(value) > 512:
        raise ArchiveBoundaryError("Invalid update path")
    parts = value.split("/")
    if len(parts) > 32 or any(
        not part
        or part in {".", ".."}
        or len(part) > 128
        or part[-1] in {".", " "}
        or any(ord(char) < 32 or char in '\\:<>"|?*' for char in part)
        or _RESERVED.match(part)
        for part in parts
    ):
        raise ArchiveBoundaryError("Invalid update path")
    return Path(*parts)


def portable_segment(value: str) -> str:
    path = portable_path(value)
    if len(path.parts) != 1:
        raise ArchiveBoundaryError("Update identifier must be one path segment")
    return value


def differential_base_reference(value: str) -> tuple[str, str]:
    """Read the explicit ID and version carried by a signed base reference."""
    if value.count("@") != 1:
        raise ArchiveBoundaryError("Differential update requires an ID@version base reference")
    package_id, version = value.split("@")
    return portable_segment(package_id), portable_segment(version)


class _BoundedReader(io.BufferedIOBase):
    """Only forward reads; cap decompressed bytes and tar metadata allocations."""

    def __init__(self, stream: IO[bytes] | gzip.GzipFile) -> None:
        super().__init__()
        self.stream = stream
        self.position = 0

    def tell(self) -> int:
        return self.position

    def read(self, size: int | None = -1) -> bytes:
        if (
            size is None
            or size < 0
            or size > MAX_METADATA_READ
            or self.position + size > MAX_ARCHIVE_BYTES
        ):
            raise ArchiveBoundaryError("Update archive exceeds read limits")
        data = self.stream.read(size)
        self.position += len(data)
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        target = offset if whence == 0 else self.position + offset
        if whence not in {0, 1} or target < self.position or target > MAX_ARCHIVE_BYTES:
            raise ArchiveBoundaryError("Invalid update archive offset")
        while self.position < target:
            if not self.read(min(65536, target - self.position)):
                raise ArchiveBoundaryError("Truncated update archive")
        return self.position


class _BoundedTarFile(tarfile.TarFile):
    _header_depth = 0
    _header_count = 0


class _BoundedTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive: tarfile.TarFile) -> tarfile.TarInfo:
        # tarfile recursively processes GNU/PAX extension headers before its
        # iterator exposes a member. Bound that hidden work before dispatch.
        if not isinstance(archive, _BoundedTarFile):
            raise ArchiveBoundaryError("Unbounded update parser")
        archive._header_count += 1
        archive._header_depth += 1
        try:
            if archive._header_count > MAX_MEMBERS or archive._header_depth > MAX_METADATA_DEPTH:
                raise ArchiveBoundaryError("Update metadata chain exceeds limits")
            if self.type == tarfile.GNUTYPE_SPARSE:
                raise ArchiveBoundaryError("Sparse update members are unsupported")
            # This stdlib dispatch hook is not declared by typeshed. Its result
            # must still be a TarInfo before any caller may use it.
            member = getattr(super(), "_proc_member")(archive)
            if not isinstance(member, tarfile.TarInfo):
                raise ArchiveBoundaryError("Invalid update parser result")
            return member
        finally:
            archive._header_depth -= 1


def extract_update_archive(
    archive_path: Path, destination: Path, *, allow_plain_tar: bool = False
) -> None:
    """Extract only bounded, unique regular files and directories into private staging.

    PAX metadata reads are capped independently. Links, sparse files, special
    entries, path aliases and conflicting file/directory members are refused.
    The caller owns the empty private destination and removes it on any error.
    """

    names: set[str] = set()
    files: set[str] = set()
    directories: set[str] = set()
    total = 0
    root_seen = False
    stream: IO[bytes] | gzip.GzipFile
    with ExitStack() as handles:
        if allow_plain_tar:
            raw = handles.enter_context(archive_path.open("rb"))
            stream = raw
            if raw.peek(2)[:2] == b"\x1f\x8b":
                stream = handles.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
        else:
            stream = handles.enter_context(gzip.open(archive_path, "rb"))
        reader = _BoundedReader(stream)
        # tarfile uses read/seek/tell only; the adapter deliberately exposes
        # forward-only IO so metadata cannot trigger an unbounded gzip seek.
        with _BoundedTarFile.open(
            fileobj=cast(IO[bytes], reader), mode="r:", tarinfo=_BoundedTarInfo
        ) as archive:
            for count, member in enumerate(archive, 1):
                if count > MAX_MEMBERS:
                    raise ArchiveBoundaryError("Too many update archive members")
                if not (member.isfile() or member.isdir()) or member.issparse():
                    raise ArchiveBoundaryError("Update archive contains a non-regular member")
                value = (
                    member.name[:-1]
                    if member.isdir() and member.name.endswith("/")
                    else member.name
                )
                if allow_plain_tar and value == "." and member.isdir():
                    if root_seen or member.size:
                        raise ArchiveBoundaryError("Invalid root update directory")
                    root_seen = True
                    continue
                if allow_plain_tar:
                    value = value.removeprefix("./")
                relative = portable_path(value)
                key = relative.as_posix().casefold()
                ancestors = {
                    parent.as_posix().casefold()
                    for parent in relative.parents
                    if parent != Path(".")
                }
                if (
                    key in names
                    or key in files
                    or ancestors & files
                    or (member.isfile() and key in directories)
                ):
                    raise ArchiveBoundaryError("Duplicate or conflicting update archive member")
                names.add(key)
                directories.update(ancestors)
                target = destination / relative
                if member.isdir():
                    if member.size != 0:
                        raise ArchiveBoundaryError("Invalid update directory size")
                    directories.add(key)
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                limit = (
                    MAX_METADATA_READ
                    if key in {"manifest.json", "manifest.sig"}
                    else MAX_FILE_BYTES
                )
                if member.size < 0 or member.size > limit:
                    raise ArchiveBoundaryError("Update member exceeds size limit")
                total += member.size
                if total > MAX_ARCHIVE_BYTES:
                    raise ArchiveBoundaryError("Update contents exceed size limit")
                files.add(key)
                source = archive.extractfile(member)
                if source is None:
                    raise ArchiveBoundaryError("Missing update file content")
                target.parent.mkdir(parents=True, exist_ok=True)
                remaining = member.size
                with source, target.open("xb") as output:
                    while remaining:
                        chunk = source.read(min(65536, remaining))
                        if not chunk:
                            raise ArchiveBoundaryError("Truncated update file")
                        output.write(chunk)
                        remaining -= len(chunk)
                if allow_plain_tar:
                    target.chmod(stat.S_IMODE(target.stat().st_mode) | (member.mode & 0o111))


def _zip_members(
    archive: zipfile.ZipFile, reserved: frozenset[str]
) -> list[tuple[zipfile.ZipInfo, Path]]:
    entries = archive.infolist()
    if len(entries) > MAX_MEMBERS:
        raise ArchiveBoundaryError("Too many desktop update members")
    names: dict[str, Path] = {}
    explicit: set[str] = set()
    files: set[str] = set()
    parents: set[str] = set()
    members: list[tuple[zipfile.ZipInfo, Path]] = []
    total = 0
    for entry in entries:
        is_dir = entry.is_dir()
        name = entry.orig_filename.removesuffix("/") if is_dir else entry.orig_filename
        relative = portable_path(name)
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if mode not in {0, stat.S_IFDIR if is_dir else stat.S_IFREG} or (
            entry.external_attr & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ArchiveBoundaryError("Desktop update contains a non-regular member")
        if relative.parts[0].casefold() in reserved:
            raise ArchiveBoundaryError("Desktop update contains the reserved manifest path")
        key = relative.as_posix().casefold()
        if key in explicit or (key in parents and not is_dir):
            raise ArchiveBoundaryError("Duplicate or conflicting desktop update member")
        explicit.add(key)
        for path in (relative, *relative.parents[:-1]):
            folded = path.as_posix().casefold()
            if names.setdefault(folded, path).as_posix() != path.as_posix() or folded in files:
                raise ArchiveBoundaryError("Conflicting desktop update paths")
            if path != relative:
                parents.add(folded)
        if not is_dir:
            files.add(key)
        total += entry.file_size
        if (
            entry.file_size < 0
            or entry.file_size > MAX_FILE_BYTES
            or total > MAX_ARCHIVE_BYTES
            or (is_dir and entry.file_size != 0)
        ):
            raise ArchiveBoundaryError("Desktop update member exceeds size limits")
        members.append((entry, relative))
    return members


def extract_update_zip(
    archive: IO[bytes], destination: Path, *, reserved: frozenset[str] = frozenset()
) -> None:
    destination.mkdir()
    with zipfile.ZipFile(archive, "r") as handle:
        for entry, relative in _zip_members(handle, reserved):
            target = destination / relative
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                executable = (entry.external_attr >> 16) & 0o111
                if executable and sys.platform != "win32":
                    target.chmod(stat.S_IMODE(target.stat().st_mode) | executable)


def require_inventory(directory: Path, artifact_paths: list[str]) -> None:
    """Require the complete file inventory to be authenticated by the manifest."""

    expected = {"manifest.json"}
    if (directory / "manifest.sig").exists():
        expected.add("manifest.sig")
    folded = {name.casefold() for name in expected}
    for value in artifact_paths:
        canonical = portable_path(value).as_posix()
        if canonical.casefold() in folded:
            raise ArchiveBoundaryError("Duplicate update artifact")
        expected.add(canonical)
        folded.add(canonical.casefold())
    actual = {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }
    if actual != expected:
        raise ArchiveBoundaryError("Update archive inventory does not match its manifest")
