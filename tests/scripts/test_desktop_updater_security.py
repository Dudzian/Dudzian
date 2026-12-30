from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from collections.abc import Callable
from io import BytesIO, TextIOWrapper
from pathlib import Path
from unittest.mock import patch

import pytest

from bot_core.security.signing import build_hmac_signature
from core.update import publication
from core.update.desktop_signature import desktop_update_payload
from scripts import build_desktop_installer, desktop_updater, sign_desktop_update
from scripts.deploy import offline_packager


_KEY = "synthetic-updater-key"


@pytest.fixture(autouse=True)
def _redirect_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(_KEY.encode("utf-8") + b"\n")))


def _archive(path: Path, content: bytes = b"AAAA") -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as handle:
        handle.writestr("app.txt", content)


def _signature(archive: Path, manifest: Path, destination: Path) -> None:
    payload = {
        "schema": "cryptohunter.desktop-update.v2",
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archive_size": archive.stat().st_size,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    destination.write_text(
        build_hmac_signature(payload, key=_KEY.encode())["value"], encoding="utf-8"
    )


def _args(archive: Path, manifest: Path, signature: Path, target: Path) -> list[str]:
    return [
        "--archive",
        str(archive),
        "--manifest",
        str(manifest),
        "--signature",
        str(signature),
        "--key-stdin",
        "--target",
        str(target),
    ]


def test_metadata_only_signature_is_rejected_before_mutation(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    signature = tmp_path / "update.sig"
    signature.write_text(
        build_hmac_signature(
            {"archive": str(archive.resolve()), "size": archive.stat().st_size},
            key=_KEY.encode(),
        )["value"],
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic"}', encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    (target / "app.txt").write_bytes(b"KEEP")
    backup = tmp_path / "backup"
    with pytest.raises(SystemExit, match="signature"):
        desktop_updater.run(_args(archive, manifest, signature, target) + ["--backup", str(backup)])
    assert (target / "app.txt").read_bytes() == b"KEEP"
    assert not backup.exists()


def test_content_signature_distinguishes_archive_and_manifest() -> None:
    original = desktop_update_payload(BytesIO(b"first archive"), b"{}")
    other_archive = desktop_update_payload(BytesIO(b"second archive"), b"{}")
    other_manifest = desktop_update_payload(BytesIO(b"first archive"), b'{"version": 2}')

    assert original["archive_sha256"] != other_archive["archive_sha256"]
    assert original["manifest_sha256"] != other_manifest["manifest_sha256"]


def test_invalid_signature_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic-1"}', encoding="utf-8")
    signature = tmp_path / "update.sig"
    signature.write_text("synthetic-invalid-signature", encoding="utf-8")
    target = tmp_path / "target"
    with pytest.raises(SystemExit, match="signature"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    assert not target.exists()


def test_content_signature_survives_distribution_rename(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic-1"}', encoding="utf-8")
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    moved = tmp_path / "renamed.zip"
    archive.rename(moved)
    target = tmp_path / "target"
    assert desktop_updater.run(_args(moved, manifest, signature, target)) == 0
    assert (target / "app.txt").read_bytes() == b"AAAA"
    assert json.loads((target / "update_manifest.json").read_bytes()) == {"version": "synthetic-1"}


def test_signer_and_updater_use_the_same_content_contract(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic-1"}', encoding="utf-8")
    signature = tmp_path / "update.sig"
    key_file = tmp_path / "synthetic-key"
    key_file.write_text(_KEY + "\n", encoding="utf-8")
    assert (
        sign_desktop_update.run(
            [
                "--archive",
                str(archive),
                "--manifest",
                str(manifest),
                "--signature",
                str(signature),
                "--key-file",
                str(key_file),
            ]
        )
        == 0
    )
    target = tmp_path / "target"
    assert desktop_updater.run(_args(archive, manifest, signature, target)) == 0
    assert (target / "app.txt").read_bytes() == b"AAAA"


def test_update_reads_each_distribution_input_once(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic-1"}', encoding="utf-8")
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    target = tmp_path / "target"
    with patch.object(
        desktop_updater, "open_update_source", wraps=desktop_updater.open_update_source
    ) as tracked_open:
        assert desktop_updater.run(_args(archive, manifest, signature, target)) == 0

    opened_paths = [call.args[0] for call in tracked_open.call_args_list]
    assert sorted(opened_paths) == sorted([archive, manifest, signature])
    assert (target / "app.txt").read_bytes() == b"AAAA"
    assert json.loads((target / "update_manifest.json").read_bytes()) == {"version": "synthetic-1"}


@pytest.mark.parametrize("manifest_text", ["[]", "null", "{broken"])
def test_signed_invalid_manifest_is_rejected_before_mutation(
    tmp_path: Path, manifest_text: str
) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(manifest_text, encoding="utf-8")
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    target = tmp_path / "target"
    with pytest.raises(SystemExit, match="manifest"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    assert not target.exists()


def test_empty_signing_key_cannot_authorize_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    target = tmp_path / "target"
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO()))
    with pytest.raises(SystemExit, match="nonempty"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    assert not target.exists()


@pytest.mark.parametrize(("key", "reason"), [(b"\xff", "UTF-8"), (b"x" * 4097, "input size limit")])
def test_malformed_key_input_is_refused_before_opening_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: bytes, reason: str
) -> None:
    target = tmp_path / "target"
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(key)))
    with pytest.raises(SystemExit, match=reason):
        desktop_updater.run(
            _args(
                tmp_path / "archive.zip", tmp_path / "manifest.json", tmp_path / "signature", target
            )
        )
    assert not target.exists()


def test_key_input_does_not_read_from_echoing_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ConsoleInput(BytesIO):
        def isatty(self) -> bool:
            return True

        def read(self, size: int | None = -1) -> bytes:
            raise AssertionError("Key material must not be read from an echoing console")

    monkeypatch.setattr(sys, "stdin", TextIOWrapper(ConsoleInput()))
    with pytest.raises(SystemExit, match="redirected input"):
        desktop_updater.run(
            _args(
                tmp_path / "archive.zip",
                tmp_path / "manifest.json",
                tmp_path / "signature",
                tmp_path / "target",
            )
        )


@pytest.mark.parametrize(
    ("run", "args", "obsolete_option"),
    [
        (
            desktop_updater.run,
            [
                "--archive",
                "archive.zip",
                "--manifest",
                "manifest.json",
                "--signature",
                "update.sig",
                "--target",
                "unused",
                "--key-stdin",
            ],
            "--key",
        ),
        (build_desktop_installer.main, ["--build-dir", "unused"], "--signing-key"),
        (offline_packager.main, ["--ui-build", "unused"], "--signing-key"),
        (
            sign_desktop_update.run,
            [
                "--archive",
                "archive.zip",
                "--manifest",
                "manifest.json",
                "--signature",
                "update.sig",
                "--key-file",
                "unused",
            ],
            "--key",
        ),
    ],
)
def test_legacy_key_arguments_are_rejected_without_echo(
    run: Callable[[list[str]], int],
    args: list[str],
    obsolete_option: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run([*args, obsolete_option, _KEY])
    assert excinfo.value.code == 2
    output = capsys.readouterr()
    assert _KEY not in output.err + output.out


def test_updater_cli_reads_redirected_key_without_echo(tmp_path: Path) -> None:
    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic-1"}', encoding="utf-8")
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    target = tmp_path / "target"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.desktop_updater",
            *_args(archive, manifest, signature, target),
        ],
        input=_KEY.encode("utf-8") + b"\n",
        capture_output=True,
        check=False,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert _KEY.encode("utf-8") not in result.stdout + result.stderr
    assert (target / "app.txt").read_bytes() == b"AAAA"


def _signed_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    archive, manifest, signature = (
        tmp_path / "update.zip",
        tmp_path / "manifest.json",
        tmp_path / "update.sig",
    )
    _archive(archive, b"NEW")
    manifest.write_text('{"version":"two"}', encoding="utf-8")
    _signature(archive, manifest, signature)
    return archive, manifest, signature


def test_desktop_overlay_keeps_user_files_and_previous_backup(tmp_path: Path) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    target, backup = tmp_path / "active", tmp_path / "backups"
    target.mkdir()
    backup.mkdir()
    (target / "app.txt").write_bytes(b"PREVIOUS")
    (target / "preferences.ini").write_bytes(b"USER")
    (backup / "bot_shell_backup.zip").write_bytes(b"OLD BACKUP")

    assert (
        desktop_updater.run(_args(archive, manifest, signature, target) + ["--backup", str(backup)])
        == 0
    )
    assert (target / "app.txt").read_bytes() == b"NEW"
    assert (target / "preferences.ini").read_bytes() == b"USER"
    assert (backup / "bot_shell_backup.zip").read_bytes() == b"OLD BACKUP"
    with zipfile.ZipFile(next(backup.glob("bot_shell_backup-*.zip"))) as previous:
        assert previous.read("app.txt") == b"PREVIOUS"
        assert previous.read("preferences.ini") == b"USER"
    assert not list(tmp_path.glob(".desktop-update-*"))


def _inject_workspace_rename(monkeypatch, rename):
    # Only paths derived from this publication workspace receive the fault.
    class WorkspacePath(type(Path())):
        pass

    WorkspacePath.rename = rename
    staged = publication.StagedDirectory

    def stage(target, workspace):
        return staged(target, WorkspacePath(workspace))

    monkeypatch.setattr(publication, "StagedDirectory", stage)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("phase", ["extract", "publish", "after-publish"])
def test_desktop_recovers_from_handled_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool, phase: str
) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    target = tmp_path / "active"
    if existing:
        target.mkdir()
        (target / "app.txt").write_bytes(b"PREVIOUS")

    extract, rename = desktop_updater._extract, Path.rename

    def fail_extract(snapshot, destination):
        extract(snapshot, destination)
        raise OSError("synthetic extraction error")

    def fail_rename(source, destination):
        if source.name == "prepared" and phase == "publish":
            raise OSError("synthetic publication error")
        result = rename(source, destination)
        if source.name == "prepared" and phase == "after-publish":
            raise OSError("synthetic error after publication")
        return result

    if phase == "extract":
        monkeypatch.setattr(desktop_updater, "_extract", fail_extract)
    else:
        _inject_workspace_rename(monkeypatch, fail_rename)

    with pytest.raises(OSError, match="synthetic"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    if existing:
        assert (target / "app.txt").read_bytes() == b"PREVIOUS"
        assert not (target / "update_manifest.json").exists()
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".desktop-update-*"))


def test_desktop_preserves_data_when_rollback_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    target = tmp_path / "active"
    target.mkdir()
    (target / "app.txt").write_bytes(b"PREVIOUS")
    rename = Path.rename

    def fail(source, destination):
        if source.name in {"prepared", "previous"}:
            raise PermissionError("synthetic denial")
        return rename(source, destination)

    _inject_workspace_rename(monkeypatch, fail)
    with pytest.raises(SystemExit, match="zachowano kopię"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    previous = next(tmp_path.glob(".desktop-update-*/previous"))
    assert (previous / "app.txt").read_bytes() == b"PREVIOUS"


@pytest.mark.parametrize(
    "members",
    [
        ["App.txt", "app.txt"],
        ["directory", "directory/file"],
        ["Directory/one", "directory/two"],
        ["update_manifest.json"],
    ],
)
def test_desktop_refuses_conflicting_archive_members(tmp_path: Path, members: list[str]) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    with zipfile.ZipFile(archive, "w") as output:
        for name in members:
            output.writestr(name, b"DATA")
    _signature(archive, manifest, signature)
    with pytest.raises(SystemExit, match="update"):
        desktop_updater.run(_args(archive, manifest, signature, tmp_path / "active"))
    assert not (tmp_path / "active").exists()
    assert not list(tmp_path.glob(".desktop-update-*"))


def test_desktop_refuses_to_overwrite_local_symlink(tmp_path: Path) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    target = tmp_path / "active"
    target.mkdir()
    outside = tmp_path / "user.txt"
    outside.write_bytes(b"USER")
    try:
        (target / "app.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(SystemExit, match="koliduje"):
        desktop_updater.run(_args(archive, manifest, signature, target))
    assert outside.read_bytes() == b"USER"
    assert (target / "app.txt").is_symlink()


def test_desktop_backup_failure_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, manifest, signature = _signed_inputs(tmp_path)
    target, backup = tmp_path / "active", tmp_path / "backup"
    target.mkdir()
    (target / "app.txt").write_bytes(b"PREVIOUS")

    def fail_backup(*args, **kwargs):
        raise OSError("synthetic backup error")

    monkeypatch.setattr(desktop_updater.shutil, "make_archive", fail_backup)
    with pytest.raises(OSError, match="backup error"):
        desktop_updater.run(_args(archive, manifest, signature, target) + ["--backup", str(backup)])
    assert (target / "app.txt").read_bytes() == b"PREVIOUS"
    assert not list(backup.iterdir())
    assert not list(tmp_path.glob(".desktop-update-*"))


@pytest.mark.timeout(5)
@pytest.mark.parametrize("role", ["archive", "manifest", "signature"])
@pytest.mark.parametrize("kind", ["directory", "symlink", "fifo", "parent-symlink"])
def test_sources_require_ordinary_files(tmp_path, monkeypatch, role, kind):
    import os

    archive = tmp_path / "update.zip"
    _archive(archive)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"synthetic"}')
    signature = tmp_path / "update.sig"
    _signature(archive, manifest, signature)
    paths = dict(archive=archive, manifest=manifest, signature=signature)
    selected = paths[role]
    original = selected.rename(tmp_path / "original")
    if kind == "directory":
        selected.mkdir()
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO creation is unavailable")
        os.mkfifo(selected)
    else:
        try:
            if kind == "symlink":
                selected.symlink_to(original)
            else:
                parent = tmp_path / "redirected"
                parent.symlink_to(tmp_path, target_is_directory=True)
                paths[role] = parent / original.name
        except OSError:
            pytest.skip("Symlink creation is unavailable")

    target = tmp_path / "active"
    target.mkdir()
    marker = target / "app.txt"
    marker.write_bytes(b"old")
    monkeypatch.setattr(
        desktop_updater, "stage_directories", lambda *a, **k: pytest.fail("staging started")
    )
    with pytest.raises(SystemExit, match="ordinary updater source"):
        desktop_updater.run(_args(paths["archive"], paths["manifest"], paths["signature"], target))
    assert marker.read_bytes() == b"old"
