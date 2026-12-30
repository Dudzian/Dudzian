from __future__ import annotations

import json
import secrets
import shutil
import sys
import tarfile
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import pytest

from bot_core.runtime import stage6_preset_cli
from bot_core.security.base import SecretStorageError
from bot_core.security.file_storage import EncryptedFileSecretStorage
from core.update.offline_updater import OfflinePackageError, import_offline_package
from deploy.packaging.offline_package import build_offline_package
from scripts import desktop_updater, sign_desktop_update


def test_offline_import_accepts_signed_replacement_after_rejecting_wrong_key(
    tmp_path: Path,
) -> None:
    payload_dir = tmp_path / "release"
    payload_dir.mkdir()
    member = payload_dir / "version.txt"
    member.write_bytes(b"original release")
    key = secrets.token_bytes(48)
    packages = tmp_path / "packages"
    original = build_offline_package(
        package_id="desktop",
        version="1.0.0",
        payload_dir=payload_dir,
        output_path=tmp_path / "original.dudzianpkg",
        signing_key=key,
    )
    active = import_offline_package(original, packages, hmac_key=key)
    active_payload = active.artifacts["payload.tar"]
    active_manifest = active.target_directory / "manifest.json"
    original_payload = active_payload.read_bytes()
    original_manifest = active_manifest.read_bytes()

    member.write_bytes(b"corrected release")
    replacement = build_offline_package(
        package_id="desktop",
        version="1.0.0",
        payload_dir=payload_dir,
        output_path=tmp_path / "replacement.dudzianpkg",
        signing_key=key,
    )
    with pytest.raises(OfflinePackageError, match="Podpis kryptograficzny pakietu"):
        import_offline_package(replacement, packages, hmac_key=secrets.token_bytes(48))
    assert active_payload.read_bytes() == original_payload
    assert active_manifest.read_bytes() == original_manifest
    assert list(packages.iterdir()) == [active.target_directory]

    updated = import_offline_package(replacement, packages, hmac_key=key)
    assert updated.target_directory == active.target_directory
    with tarfile.open(updated.artifacts["payload.tar"]) as archive:
        installed = archive.extractfile(member.name)
        assert installed is not None
        with installed:
            assert installed.read() == b"corrected release"
    assert list(packages.iterdir()) == [updated.target_directory]


def test_preset_cli_recovers_exported_vault_only_with_correct_passphrase(tmp_path: Path) -> None:
    core_config = tmp_path / "core.yaml"
    shutil.copyfile(Path("config/core.yaml"), core_config)
    output_config = tmp_path / "updated.yaml"
    preset = tmp_path / "preset.json"
    preset.write_text('{"fraction": 0.2}', encoding="utf-8")
    passphrase = secrets.token_hex(24)
    fixture_value = secrets.token_hex(24)
    source = EncryptedFileSecretStorage(tmp_path / "source.vault", passphrase)
    source.set_secret("fixture", fixture_value)
    backup = tmp_path / "backup.txt"
    backup.write_text(source.export_backup(), encoding="utf-8")
    target = tmp_path / "target.vault"
    existing = EncryptedFileSecretStorage(target, passphrase)
    existing.set_secret("fixture", "previous local value")
    before = target.read_bytes()
    passfile = tmp_path / "passphrase.txt"
    passfile.touch(mode=0o600)
    passfile.write_text(secrets.token_hex(24), encoding="utf-8")

    arguments = [
        "--core-config",
        str(core_config),
        "--preset",
        str(preset),
        "--output",
        str(output_config),
        "--secrets-output",
        str(target),
        "--secrets-recover-from",
        str(backup),
        "--secret-passphrase-file",
        str(passfile),
    ]
    with pytest.raises(SecretStorageError):
        stage6_preset_cli.main(arguments)
    assert target.read_bytes() == before
    assert not list(tmp_path.glob(".secret-recovery-*"))

    passfile.write_text(passphrase, encoding="utf-8")
    assert stage6_preset_cli.main(arguments) == 0
    assert EncryptedFileSecretStorage(target, passphrase).get_secret("fixture") == fixture_value
    assert not list(tmp_path.glob(".secret-recovery-*"))


def test_oem_tools_verify_distribution_before_preserving_and_updating_installation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = tmp_path / "release"
    release.mkdir()
    version = Path("version.txt")
    (release / version).write_text("new release", encoding="utf-8")
    archive = Path(shutil.make_archive(str(tmp_path / "desktop"), "zip", release))
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"1.0.1"}', encoding="utf-8")
    signature = tmp_path / "desktop.sig"
    key = secrets.token_hex(48)
    key_file = tmp_path / "signer.key"
    key_file.touch(mode=0o600)
    key_file.write_text(key, encoding="utf-8")
    distribution = ["--archive", str(archive), "--manifest", str(manifest)]
    distribution += ["--signature", str(signature)]
    assert sign_desktop_update.run([*distribution, "--key-file", str(key_file)]) == 0

    installed = tmp_path / "installed"
    installed.mkdir()
    installed_version = installed / version
    installed_version.write_text("previous release", encoding="utf-8")
    backup = tmp_path / "backup"
    previous_archive = Path(shutil.make_archive(str(tmp_path / "previous"), "zip", installed))
    previous_manifest = tmp_path / "previous-manifest.json"
    previous_manifest.write_text('{"version":"1.0.0"}', encoding="utf-8")
    install_options = [
        "--target",
        str(installed),
        "--backup",
        str(backup),
        "--key-stdin",
        "--signature",
        str(signature),
    ]
    for candidate_archive, candidate_manifest in (
        (previous_archive, manifest),
        (archive, previous_manifest),
    ):
        monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(key.encode("utf-8"))))
        with pytest.raises(SystemExit, match="Updater signature verification failed"):
            desktop_updater.run(
                [
                    "--archive",
                    str(candidate_archive),
                    "--manifest",
                    str(candidate_manifest),
                    *install_options,
                ]
            )
        assert not backup.exists()
        assert list(installed.iterdir()) == [installed_version]
        assert installed_version.read_text(encoding="utf-8") == "previous release"

    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(key.encode("utf-8"))))
    assert (
        desktop_updater.run(
            ["--archive", str(archive), "--manifest", str(manifest), *install_options]
        )
        == 0
    )
    assert installed_version.read_text(encoding="utf-8") == "new release"
    assert json.loads((installed / "update_manifest.json").read_bytes()) == {"version": "1.0.1"}
    with ZipFile(backup / "bot_shell_backup.zip") as preserved:
        assert preserved.read(version.as_posix()) == b"previous release"
