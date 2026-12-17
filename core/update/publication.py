"""Serialize filesystem publication and retain the previous version until commit."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from uuid import uuid4


class PublicationError(RuntimeError):
    """The update could not safely publish or restore its active directories."""


_PREFIXES = (".offline-import-", ".offline-release-", ".desktop-update-", ".qt-update-")

_LOG = logging.getLogger(__name__)
_MARKER = "publishing"
_STATE = "publication-state"
_MEMBERSHIP = "publication-membership"
_OPERATION = "publication-operation"
_METADATA_LIMIT = 32768


class _PublicationState(StrEnum):
    PREPARING = "przygotowanie"
    PUBLISHING = "publikacja rozpoczęta"
    COMMITTED = "publikacja zatwierdzona"
    RESTORED = "poprzedni stan przywrócony"
    RECOVERY = "odzyskiwanie wymagane"


def _write_marker(path: Path, value: str) -> None:
    temporary = path.with_suffix(".pending")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _read_marker(path: Path, limit: int) -> str:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or _reparse(info):
        raise ValueError("Invalid publication marker")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Publication marker exceeds size limit")
    return raw.decode("utf-8")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate publication metadata field")
    return fields


def _read_metadata(path: Path) -> dict[str, object]:
    value = json.loads(_read_marker(path, _METADATA_LIMIT), object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError("Invalid publication metadata")
    return value


def _write_metadata(path: Path, value: dict[str, object]) -> None:
    encoded = json.dumps(value, separators=(",", ":"))
    if len(encoded) > _METADATA_LIMIT:
        raise PublicationError("Metadane operacji publikacji przekraczają limit")
    _write_marker(path, encoded)


def _workspace_path(value: str) -> Path:
    path = Path(value)
    if (
        not path.is_absolute()
        or ".." in path.parts
        or "\x00" in value
        or str(path) != value
        or not path.name.startswith(_PREFIXES)
    ):
        raise ValueError("Invalid publication workspace path")
    return path


def _workspace_identity(path: Path) -> list[int]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or _reparse(info) or not info.st_ino:
        raise ValueError("Invalid publication workspace")
    return [info.st_dev, info.st_ino]


def _valid_member(path: str, identity: object) -> bool:
    _workspace_path(path)
    return (
        isinstance(identity, list)
        and len(identity) == 2
        and all(type(value) is int for value in identity)
        and identity[0] >= 0
        and identity[1] > 0
    )


def _needs_recovery(workspace: Path) -> bool:
    marker = workspace / _MARKER
    try:
        if _stat(marker) is None:
            return False
        reference = _read_marker(marker, _METADATA_LIMIT)
        state_file = Path(reference)
        coordinator = _workspace_path(str(state_file.parent))
        if reference != str(coordinator / _STATE):
            return True

        membership = _read_metadata(workspace / _MEMBERSHIP)
        operation_id = membership.get("operation_id")
        if (
            membership.keys() != {"operation_id", "coordinator"}
            or not isinstance(operation_id, str)
            or re.fullmatch(r"[a-f0-9]{32}", operation_id) is None
            or membership.get("coordinator") != str(coordinator)
        ):
            return True

        operation = _read_metadata(coordinator / _OPERATION)
        participants = operation.get("participants")
        if (
            operation.keys() != {"operation_id", "coordinator", "participants"}
            or operation.get("operation_id") != operation_id
            or operation.get("coordinator") != str(coordinator)
            or not isinstance(participants, dict)
            or not all(_valid_member(path, identity) for path, identity in participants.items())
            or participants.get(str(coordinator)) != _workspace_identity(coordinator)
            or participants.get(str(workspace)) != _workspace_identity(workspace)
        ):
            return True

        state = _read_marker(state_file, 64)
        return state not in {
            _PublicationState.PREPARING,
            _PublicationState.COMMITTED,
            _PublicationState.RESTORED,
        }
    except (OSError, ValueError, RecursionError):
        return True


def _qualified_name(name: str) -> str:
    return unicodedata.normalize("NFD", name).casefold()


def _target_token(target: Path) -> str:
    # The file lives in the canonical parent. A filesystem alias of that
    # parent therefore opens the same file, including on case-insensitive FSes.
    return hashlib.sha256(_qualified_name(target.name).encode("utf-8")).hexdigest()


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _reparse(info: os.stat_result) -> bool:
    return bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def require_real_directory(path: Path) -> None:
    info = _stat(path)
    if info is not None and (not stat.S_ISDIR(info.st_mode) or _reparse(info)):
        raise PublicationError(f"Cel aktualizacji nie jest katalogiem zwykłym: {path}")


def _target_path(path: Path) -> Path:
    path = path.expanduser().absolute()
    if path == path.parent or path.name in {"", ".", ".."}:
        raise PublicationError(f"Niedozwolony katalog docelowy: {path}")
    path = path.parent.resolve() / path.name
    if path.is_symlink():
        raise PublicationError(f"Niedozwolony katalog docelowy: {path}")
    require_real_directory(path)
    path = path.resolve()
    if _qualified_name(path.name).startswith(_PREFIXES):
        raise PublicationError(f"Zastrzeżona nazwa katalogu: {path}")
    if os.path.ismount(path):
        raise PublicationError(f"Cel aktualizacji jest punktem montowania: {path}")
    return path


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def _overlap(left: Path, right: Path) -> bool:
    def contains(parent: Path, child: Path) -> bool:
        prefix = tuple(map(_qualified_name, parent.parts))
        return tuple(map(_qualified_name, child.parts[: len(prefix)])) == prefix or any(
            _same_path(parent, ancestor) for ancestor in (child, *child.parents)
        )

    return contains(left, right) or contains(right, left)


def require_disjoint(paths: Sequence[Path]) -> None:
    resolved = [path.expanduser().resolve() for path in paths]
    for index, left in enumerate(resolved):
        for right in resolved[index + 1 :]:
            if _overlap(left, right):
                raise PublicationError(f"Ścieżki aktualizacji nakładają się: {left}, {right}")


def validate_tree(directory: Path, *, allow_symlinks: bool = True) -> None:
    """Never discard, recurse through or copy a mounted or special member."""
    with os.scandir(directory) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode) and allow_symlinks:
                continue
            path = Path(entry.path)
            if _reparse(info):
                raise PublicationError(f"Niedozwolony typ pliku w katalogu aktualizacji: {path}")
            if stat.S_ISDIR(info.st_mode) and not os.path.ismount(path):
                validate_tree(path, allow_symlinks=allow_symlinks)
            elif not stat.S_ISREG(info.st_mode):
                raise PublicationError(f"Niedozwolony typ pliku w katalogu aktualizacji: {path}")


def _linux_mount_points() -> tuple[Path, ...]:
    # is_mount() cannot see a bind mount on the same device. Removing the
    # previous tree must never descend into such a mount.
    if sys.platform != "linux":
        return ()
    with Path("/proc/self/mountinfo").open("rb") as handle:
        return tuple(
            Path(
                os.fsdecode(
                    re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), line.split()[4])
                )
            )
            for line in handle
        )


if sys.platform == "win32":
    from ctypes import WinDLL, wintypes

    @contextmanager
    def _lock_windows_parent(parent: Path, identity: tuple[int, int]) -> Iterator[None]:
        # A kernel object is visible to processes in other sessions and leaves
        # no extra entries in the directory consumed by package readers.
        kernel32 = WinDLL("kernel32", use_last_error=True)
        create = kernel32.CreateMutexW
        create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        create.restype = wintypes.HANDLE
        wait = kernel32.WaitForSingleObject
        wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        wait.restype = wintypes.DWORD
        release = kernel32.ReleaseMutex
        release.argtypes = (wintypes.HANDLE,)
        release.restype = wintypes.BOOL
        close = kernel32.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        name = rf"Global\CryptoHunterUpdate-{identity[0]:x}-{identity[1]:x}"
        handle = create(None, False, name)
        if not handle:
            raise PublicationError(f"Nie uzyskano blokady aktualizacji katalogu: {parent}")
        try:
            acquired, abandoned = 0, 0x80
            if wait(handle, 0) not in {acquired, abandoned}:
                raise PublicationError(f"Nie uzyskano blokady aktualizacji katalogu: {parent}")
            try:
                yield
            finally:
                release(handle)
        finally:
            close(handle)


@contextmanager
def _lock_parent(parent: Path, identity: tuple[int, int]) -> Iterator[None]:
    if sys.platform == "win32":
        with _lock_windows_parent(parent, identity):
            yield
        return

    import fcntl

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(parent, flags)
    try:
        actual = os.fstat(fd)
        if not stat.S_ISDIR(actual.st_mode) or (actual.st_dev, actual.st_ino) != identity:
            raise PublicationError(f"Zmieniła się tożsamość katalogu aktualizacji: {parent}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PublicationError(f"Nie uzyskano blokady aktualizacji katalogu: {parent}") from exc
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class StagedDirectory:
    target: Path
    workspace: Path

    @property
    def prepared(self) -> Path:
        return self.workspace / "prepared"

    @property
    def previous(self) -> Path:
        return self.workspace / "previous"


@dataclass
class DirectoryPublication:
    directories: tuple[StagedDirectory, ...]
    retain_recovery: bool = False
    state: _PublicationState = _PublicationState.PREPARING

    def _set_state(self, state: _PublicationState) -> None:
        _write_marker(self.directories[0].workspace / _STATE, state)
        self.state = state

    def _settle(self, state: _PublicationState) -> None:
        self.retain_recovery = True
        try:
            self._set_state(state)
        except OSError as exc:
            location = self.directories[0].workspace
            raise PublicationError(
                f"Nie można zapisać końcowego stanu ({state}); "
                f"wymagane odzyskanie. Zachowano kopie i dane operacji: {location}"
            ) from exc
        self.retain_recovery = False

    def publish(self) -> None:
        if not self.directories:
            return
        if self.state is not _PublicationState.PREPARING:
            raise PublicationError("Publikacja została już rozpoczęta")
        for change in self.directories:
            if not change.prepared.is_dir():
                raise PublicationError(f"Brak przygotowanego katalogu: {change.target}")
            require_real_directory(change.target)

        # All participants refer to one decision. Arm every participant before
        # any active rename, then record the outcome once for the whole group.
        coordinator = self.directories[0].workspace
        membership: dict[str, object] = {
            "operation_id": uuid4().hex,
            "coordinator": str(coordinator),
        }
        try:
            participants = {
                str(change.workspace): _workspace_identity(change.workspace)
                for change in self.directories
            }
        except (OSError, ValueError) as exc:
            raise PublicationError("Nie można ustalić tożsamości przestrzeni roboczych") from exc
        _write_metadata(coordinator / _OPERATION, {**membership, "participants": participants})
        self._set_state(_PublicationState.PREPARING)
        for change in self.directories:
            _write_metadata(change.workspace / _MEMBERSHIP, membership)
            _write_marker(change.workspace / _MARKER, str(coordinator / _STATE))
        self._set_state(_PublicationState.PUBLISHING)

        started: list[StagedDirectory] = []
        try:
            for change in self.directories:
                started.append(change)
                if change.target.exists():
                    change.target.rename(change.previous)
                change.prepared.rename(change.target)
        except BaseException as failure:
            rollback_failures: list[BaseException] = []
            for change in reversed(started):
                try:
                    if not change.prepared.exists() and change.target.exists():
                        change.target.rename(change.prepared)
                    if change.previous.exists():
                        change.previous.rename(change.target)
                except BaseException as exc:
                    rollback_failures.append(exc)
            if rollback_failures:
                self.retain_recovery = True
                try:
                    self._set_state(_PublicationState.RECOVERY)
                except OSError:
                    _LOG.warning("Nie zapisano stanu odzyskiwania; zachowano znacznik publikacji")
                locations = ", ".join(
                    f"{item.target} → {item.previous if item.previous.exists() else item.workspace}"
                    for item in started
                )
                message = f"Nie można przywrócić poprzedniej wersji; zachowano kopię w katalogach: {locations}"
                if not isinstance(failure, Exception):
                    failure.add_note(message)
                    raise failure from rollback_failures[0]
                interrupt = next(
                    (exc for exc in rollback_failures if not isinstance(exc, Exception)), None
                )
                if interrupt is not None:
                    interrupt.add_note(message)
                    raise interrupt from failure
                raise PublicationError(message) from rollback_failures[0]
            self._settle(_PublicationState.RESTORED)
            raise
        self._settle(_PublicationState.COMMITTED)

    def cleanup(self, changes: Sequence[StagedDirectory]) -> None:
        if self.retain_recovery or not changes:
            return
        coordinator, *participants = changes
        detached = [self._cleanup_workspace(item) for item in participants]
        if all(detached):
            self._cleanup_workspace(coordinator)

    def _cleanup_workspace(self, change: StagedDirectory) -> bool:
        try:
            (change.workspace / _MARKER).unlink(missing_ok=True)
        except OSError as exc:
            _LOG.warning(
                "Pozostałości operacji (%s), nie usunięto znacznika w %s: %s",
                self.state,
                change.workspace,
                exc,
            )
            return False
        try:
            shutil.rmtree(change.workspace)
        except OSError as exc:
            _LOG.warning(
                "Pozostałości operacji (%s), nie usunięto katalogu %s: %s",
                self.state,
                change.workspace,
                exc,
            )
        return True


@contextmanager
def stage_directories(
    targets: Sequence[Path],
    *,
    protected: Sequence[Path] = (),
    prefix: str,
) -> Iterator[DirectoryPublication]:
    """Prepare sibling workspaces and hold all target locks through cleanup."""
    canonical = [_target_path(path) for path in targets]
    require_disjoint(canonical)
    for target in canonical:
        for path in protected:
            require_disjoint([target, path])
    parents: dict[tuple[int, int], Path] = {}
    for target in canonical:
        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)
        info = parent.stat()
        if not info.st_ino:
            raise PublicationError(f"Brak tożsamości katalogu aktualizacji: {parent}")
        parents[(info.st_dev, info.st_ino)] = parent
    with ExitStack() as locks:
        for identity, parent in sorted(parents.items()):
            locks.enter_context(_lock_parent(parent, identity))
        changes: list[StagedDirectory] = []
        publication = DirectoryPublication(())
        try:
            mounts = _linux_mount_points() if canonical else ()
            for target in canonical:
                require_real_directory(target)
                if any(mount.is_relative_to(target) for mount in mounts):
                    raise PublicationError(
                        f"Katalog aktualizacji obejmuje punkt montowania: {target}"
                    )
                if target.is_dir():
                    validate_tree(target)
                token = _target_token(target)
                for kind in _PREFIXES:
                    for workspace in target.parent.glob(f"{kind}{token}-*"):
                        if _needs_recovery(workspace):
                            raise PublicationError(
                                f"Wymagane odzyskanie celu {target}: {workspace}"
                            )
                workspace = Path(tempfile.mkdtemp(prefix=f"{prefix}{token}-", dir=target.parent))
                changes.append(StagedDirectory(target, workspace))
            publication.directories = tuple(changes)
            yield publication
        finally:
            publication.cleanup(changes)


def staged_member(directory: Path, relative: Path) -> Path:
    """An overlay must never follow a link or change a file into a directory."""
    path = directory
    for part in relative.parts[:-1]:
        path /= part
        require_real_directory(path)
    target = directory / relative
    info = _stat(target)
    if info is not None and (not stat.S_ISREG(info.st_mode) or _reparse(info)):
        raise PublicationError(f"Artefakt koliduje z istniejącą ścieżką: {target}")
    return target


def copy_overlay_file(source: Path, directory: Path, relative: Path) -> None:
    target = staged_member(directory, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
