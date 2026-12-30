from __future__ import annotations

import errno
import json
import shutil
from pathlib import Path

import pytest

from core.update.installer import (
    create_release_archive,
    install_release_archive,
    verify_release_archive,
)


def _write_file(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


@pytest.mark.timeout(5)
def test_install_and_rollback_offline_release(tmp_path: Path) -> None:
    app_root = tmp_path / "app"
    models_target = app_root / "models"
    strategies_target = app_root / "strategies"

    _write_file(models_target / "model.bin", "MODEL-ORIGINAL")
    _write_file(strategies_target / "grid.json", json.dumps({"name": "sunset"}))

    staging_root = tmp_path / "staging"
    models_source = staging_root / "models"
    strategies_source = staging_root / "strategies"
    _write_file(models_source / "model.bin", "MODEL-UPDATED")
    _write_file(strategies_source / "grid.json", json.dumps({"name": "grid"}))

    archive_path = tmp_path / "release.tar"
    signing_key = b"rollback-secret"
    create_release_archive(
        version="9.9.9",
        output_path=archive_path,
        models_dir=models_source,
        strategies_dir=strategies_source,
        signing_key=signing_key,
        signing_key_id="offline",
    )

    manifest = verify_release_archive(archive_path, signing_key=signing_key)
    assert manifest["version"] == "9.9.9"

    backup_dir = tmp_path / "backups"
    install_result = install_release_archive(
        archive_path,
        signing_key=signing_key,
        models_target=models_target,
        strategies_target=strategies_target,
        backup_dir=backup_dir,
    )

    assert install_result["installed_models"] is True
    assert install_result["installed_strategies"] is True

    backups = {name: Path(path) for name, path in install_result["backups"]}
    assert "models" in backups and backups["models"].exists()
    assert "strategies" in backups and backups["strategies"].exists()

    assert models_target.joinpath("model.bin").read_text(encoding="utf-8") == "MODEL-UPDATED"
    assert (
        json.loads(strategies_target.joinpath("grid.json").read_text(encoding="utf-8"))["name"]
        == "grid"
    )

    shutil.rmtree(models_target)
    shutil.copytree(backups["models"], models_target)
    shutil.rmtree(strategies_target)
    shutil.copytree(backups["strategies"], strategies_target)

    assert models_target.joinpath("model.bin").read_text(encoding="utf-8") == "MODEL-ORIGINAL"
    assert (
        json.loads(strategies_target.joinpath("grid.json").read_text(encoding="utf-8"))["name"]
        == "sunset"
    )


@pytest.mark.timeout(5)
def test_install_release_archive_fails_when_disk_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    models_target = app_root / "models"
    backup_dir = tmp_path / "backups"

    _write_file(models_target / "model.bin", "OLD")

    staging_root = tmp_path / "staging"
    models_source = staging_root / "models"
    _write_file(models_source / "model.bin", "NEW")

    archive_path = tmp_path / "release.tar"
    create_release_archive(
        version="1.0",
        output_path=archive_path,
        models_dir=models_source,
        strategies_dir=None,
        signing_key=b"synthetic-release-key",
    )

    def failing_copytree(src, dst, *args, **kwargs):
        Path(dst).mkdir()
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(shutil, "copytree", failing_copytree)

    with pytest.raises(OSError):
        install_release_archive(
            archive_path,
            signing_key=b"synthetic-release-key",
            models_target=models_target,
            strategies_target=None,
            backup_dir=backup_dir,
        )

    assert not backup_dir.exists()
    assert not list(app_root.glob(".offline-release-*"))
    assert models_target.joinpath("model.bin").read_text(encoding="utf-8") == "OLD"


@pytest.mark.timeout(5)
def test_install_release_archive_partial_failure_allows_manual_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "app"
    models_target = app_root / "models"
    strategies_target = app_root / "strategies"
    backup_dir = tmp_path / "backups"

    _write_file(models_target / "model.bin", "HISTORICAL_STAGE_5_FORMAT")
    _write_file(strategies_target / "grid.json", json.dumps({"name": "sunset"}))

    staging_root = tmp_path / "staging"
    models_source = staging_root / "models"
    strategies_source = staging_root / "strategies"
    _write_file(models_source / "model.bin", "UPDATED")
    _write_file(strategies_source / "grid.json", json.dumps({"name": "fresh"}))

    archive_path = tmp_path / "release.tar"
    create_release_archive(
        version="2.0",
        output_path=archive_path,
        models_dir=models_source,
        strategies_dir=strategies_source,
        signing_key=b"synthetic-release-key",
    )

    rename = Path.rename

    def fail_second_publish(source, destination):
        if source.name == "prepared" and destination == strategies_target:
            raise OSError("synthetic strategies publication failure")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_second_publish)
    with pytest.raises(OSError, match="strategies publication"):
        install_release_archive(
            archive_path,
            signing_key=b"synthetic-release-key",
            models_target=models_target,
            strategies_target=strategies_target,
            backup_dir=backup_dir,
        )

    assert len(list(backup_dir.iterdir())) == 2
    assert models_target.joinpath("model.bin").read_text() == "HISTORICAL_STAGE_5_FORMAT"
    assert json.loads(strategies_target.joinpath("grid.json").read_text()) == {"name": "sunset"}
    assert not list(app_root.glob(".offline-release-*"))


@pytest.mark.parametrize("previous_release", [False, True])
def test_managed_inventory_removes_only_previous_artifacts(
    tmp_path: Path, previous_release
) -> None:
    source = tmp_path / "old"
    key = b"synthetic-release-key"
    _write_file(source / "nested" / "obsolete.bin", "OBSOLETE")
    _write_file(source / "modified.bin", "ORIGINAL")
    _write_file(source / "model.bin", "OLD")
    old = create_release_archive(
        version="1",
        output_path=tmp_path / "old.tgz",
        models_dir=source,
        strategies_dir=None,
        signing_key=key,
    )
    models = tmp_path / "active" / "models"
    strategies = tmp_path / "active" / "strategies"
    _write_file(strategies / "marketplace.json", "STRATEGY DATA")
    if previous_release:
        shutil.copytree(source, models)
    else:
        install_release_archive(old, signing_key=key, models_target=models)
    _write_file(models / "operator.txt", "OPERATOR")
    _write_file(models / "modified.bin", "LOCALLY MODIFIED")
    source = tmp_path / "new"
    _write_file(source / "model.bin", "NEW")
    archive = create_release_archive(
        version="2",
        output_path=tmp_path / "new.tgz",
        models_dir=source,
        strategies_dir=None,
        signing_key=key,
    )

    result = install_release_archive(
        archive,
        signing_key=key,
        models_target=models,
        strategies_target=strategies,
        previous_release=old if previous_release else None,
    )
    assert result["installed_models"] is True
    assert result["installed_strategies"] is False
    assert (models / "model.bin").read_text() == "NEW"
    assert not (models / "nested").exists()
    assert (models / "operator.txt").read_text() == "OPERATOR"
    assert (models / "modified.bin").read_text() == "LOCALLY MODIFIED"
    assert (strategies / "marketplace.json").read_text() == "STRATEGY DATA"


@pytest.mark.parametrize("existing", ["none", "first", "second", "both"])
def test_publication_rolls_back_with_no_operator_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    key = b"synthetic-release-key"
    models, strategies = tmp_path / "models", tmp_path / "strategies"
    if existing in {"first", "both"}:
        _write_file(models / "model.bin", "PREVIOUS MODEL")
    if existing in {"second", "both"}:
        _write_file(strategies / "grid.json", "PREVIOUS STRATEGY")
    _write_file(tmp_path / "source-m" / "model.bin", "NEW MODEL")
    _write_file(tmp_path / "source-s" / "grid.json", "NEW STRATEGY")
    archive = create_release_archive(
        version="1",
        output_path=tmp_path / "new.tgz",
        models_dir=tmp_path / "source-m",
        strategies_dir=tmp_path / "source-s",
        signing_key=key,
    )
    rename = Path.rename

    def interrupt_second(source, destination):
        result = rename(source, destination)
        if source.name == "prepared" and destination == strategies:
            raise KeyboardInterrupt("interrupted after second publication")
        return result

    monkeypatch.setattr(Path, "rename", interrupt_second)
    with pytest.raises(KeyboardInterrupt, match="second publication"):
        install_release_archive(
            archive,
            signing_key=key,
            models_target=models,
            strategies_target=strategies,
        )
    if existing in {"first", "both"}:
        assert (models / "model.bin").read_text() == "PREVIOUS MODEL"
    else:
        assert not models.exists()
    if existing in {"second", "both"}:
        assert (strategies / "grid.json").read_text() == "PREVIOUS STRATEGY"
    else:
        assert not strategies.exists()
    assert not list(tmp_path.glob(".offline-release-*"))


def test_failed_rollback_retains_previous_even_without_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.update.publication import PublicationError

    key = b"synthetic-release-key"
    models = tmp_path / "models"
    _write_file(models / "model.bin", "ACTIVE")
    source = tmp_path / "source"
    _write_file(source / "model.bin", "UPDATE")
    archive = create_release_archive(
        version="1",
        output_path=tmp_path / "new.tgz",
        models_dir=source,
        strategies_dir=None,
        signing_key=key,
    )
    rename = Path.rename

    def fail_publish_and_restore(source, destination):
        if source.name in {"prepared", "previous"}:
            raise OSError("synthetic rename refusal")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_publish_and_restore)
    with pytest.raises(PublicationError, match="zachowano kopię"):
        install_release_archive(archive, signing_key=key, models_target=models)
    previous = next(tmp_path.glob(".offline-release-*/previous"))
    assert (previous / "model.bin").read_text() == "ACTIVE"
    with pytest.raises(PublicationError, match="Wymagane odzyskanie"):
        install_release_archive(archive, signing_key=key, models_target=models)


@pytest.mark.parametrize("conflict", ["backup", "source", "overlapping-targets", "target-link"])
def test_release_refuses_overlapping_locations(tmp_path: Path, conflict: str) -> None:
    from core.update.publication import PublicationError

    key = b"synthetic-release-key"
    models = tmp_path / "models"
    _write_file(models / "model.bin", "ACTIVE")
    _write_file(tmp_path / "source" / "model.bin", "UPDATE")
    _write_file(tmp_path / "strategies" / "s.json", "UPDATE")
    strategies = models / "nested" if conflict == "overlapping-targets" else None
    backup = models / "backup" if conflict == "backup" else None
    archive_path = (models if conflict == "source" else tmp_path) / "new.tgz"
    archive = create_release_archive(
        version="1",
        output_path=archive_path,
        models_dir=tmp_path / "source",
        strategies_dir=tmp_path / "strategies",
        signing_key=key,
    )
    target = models
    if conflict == "target-link":
        target = tmp_path / "alias"
        try:
            target.symlink_to(models, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
    with pytest.raises(PublicationError):
        install_release_archive(
            archive,
            signing_key=key,
            models_target=target,
            strategies_target=strategies,
            backup_dir=backup,
        )
    assert (models / "model.bin").read_text() == "ACTIVE"
    assert archive.exists()
    assert not list(tmp_path.glob(".offline-release-*"))
