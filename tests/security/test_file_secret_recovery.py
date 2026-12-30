"""Recovery must authenticate a candidate before changing an existing vault."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

import pytest

from bot_core.runtime import stage6_preset_cli
from bot_core.security import file_storage
from bot_core.security.base import SecretStorageError
from bot_core.security.file_storage import EncryptedFileSecretStorage


def _vault(path: Path, passphrase: str = "synthetic-passphrase") -> EncryptedFileSecretStorage:
    storage = EncryptedFileSecretStorage(path, passphrase, iterations=1)
    storage.set_secret("fixture", "synthetic-value")
    return storage


def _encode(payload: object) -> str:
    return base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


def test_recovery_wrong_passphrase_preserves_existing_vault(tmp_path: Path) -> None:
    target = tmp_path / "vault.age"
    _vault(target)
    source = _vault(tmp_path / "source.age", passphrase="backup-passphrase")
    original = target.read_bytes()
    with pytest.raises(SecretStorageError):
        EncryptedFileSecretStorage.recover_from_backup(
            target, "synthetic-passphrase", source.export_backup()
        )
    assert target.read_bytes() == original
    assert _vault_read(target) == "synthetic-value"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.age", "vault.age"]


def _vault_read(path: Path) -> str | None:
    return EncryptedFileSecretStorage(path, "synthetic-passphrase").get_secret("fixture")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"salt": "AA==", "ciphertext": "AA==", "iterations": 1},
        {"salt": "AA==", "ciphertext": "AA==", "iterations": 0},
        {"salt": [], "ciphertext": "AA==", "iterations": 1},
    ],
)
def test_recovery_invalid_backup_preserves_existing_vault(tmp_path: Path, payload: object) -> None:
    target = tmp_path / "vault.age"
    _vault(target)
    original = target.read_bytes()
    with pytest.raises(SecretStorageError):
        EncryptedFileSecretStorage.recover_from_backup(
            target, "synthetic-passphrase", _encode(payload)
        )
    assert target.read_bytes() == original
    assert _vault_read(target) == "synthetic-value"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["vault.age"]


def test_recovery_ignores_predictable_temporary_path(tmp_path: Path) -> None:
    source = _vault(tmp_path / "source.age")
    target = tmp_path / "vault.age"
    predictable = tmp_path / "vault.age.tmp"
    predictable.write_bytes(b"unrelated-synthetic-data")
    restored = EncryptedFileSecretStorage.recover_from_backup(
        target, "synthetic-passphrase", source.export_backup()
    )
    assert predictable.read_bytes() == b"unrelated-synthetic-data"
    assert restored.get_secret("fixture") == "synthetic-value"
    if os.name != "nt":
        assert target.stat().st_mode & 0o777 == 0o600


def test_recovered_storage_persists_to_final_path(tmp_path: Path) -> None:
    source = _vault(tmp_path / "source.age")
    target = tmp_path / "vault.age"
    restored = EncryptedFileSecretStorage.recover_from_backup(
        target, "synthetic-passphrase", source.export_backup()
    )
    restored.set_secret("later", "synthetic-later-value")
    reopened = EncryptedFileSecretStorage(target, "synthetic-passphrase")
    assert reopened.get_secret("later") == "synthetic-later-value"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.age", "vault.age"]


def test_recovery_replace_failure_preserves_existing_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "vault.age"
    storage = _vault(target)
    original = target.read_bytes()

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("synthetic replacement failure")

    monkeypatch.setattr("bot_core.security.file_storage.os.replace", fail_replace)
    with pytest.raises(OSError, match="synthetic replacement failure"):
        EncryptedFileSecretStorage.recover_from_backup(
            target, "synthetic-passphrase", storage.export_backup()
        )
    assert target.read_bytes() == original
    assert _vault_read(target) == "synthetic-value"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["vault.age"]


def test_recovery_refuses_symbolic_link_target_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "vault.age"
    storage = _vault(target)
    original = target.read_bytes()
    original_is_symlink = Path.is_symlink

    def is_symlink(path: Path) -> bool:
        return path == target or original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    with pytest.raises(SecretStorageError, match="dowiązaniem"):
        EncryptedFileSecretStorage.recover_from_backup(
            target, "synthetic-passphrase", storage.export_backup()
        )
    assert target.read_bytes() == original
    assert _vault_read(target) == "synthetic-value"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["vault.age"]


def _recovery_args(tmp_path: Path, target: Path, backup: Path) -> list[str]:
    preset = tmp_path / "preset.json"
    preset.write_text('{"fraction": 0.2}', encoding="utf-8")
    return [
        "--core-config",
        "config/core.yaml",
        "--preset",
        str(preset),
        "--output",
        str(tmp_path / "output.yaml"),
        "--secrets-output",
        str(target),
        "--secrets-recover-from",
        str(backup),
        "--secret-passphrase",
        "synthetic-passphrase",
    ]


def _unexpected_call(*args: object, **kwargs: object) -> None:
    pytest.fail("Recovery crossed the rejection boundary")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (r"\\?\C:\Vault\STORE ", r"c:\vault\store"),
        (r"\\.\C:\Vault\STORE.", r"c:\vault\store"),
        (r"\\?\UNC\server\share\STORE", r"\\SERVER\Share\store"),
    ],
)
def test_windows_path_comparison_normalizes_missing_aliases(left: str, right: str) -> None:
    assert stage6_preset_cli._windows_location(
        PureWindowsPath(left)
    ) == stage6_preset_cli._windows_location(PureWindowsPath(right))


def test_windows_path_comparison_refuses_an_unresolved_device() -> None:
    with pytest.raises(ValueError, match="Unresolved device path"):
        stage6_preset_cli._windows_location(PureWindowsPath(r"\\?\Volume{fixture}\vault"))


@pytest.mark.parametrize(
    "case",
    [
        "yaml",
        "relative",
        "home",
        "symlink",
        "hardlink",
        "parent-link",
        "missing",
        "dangling-link",
        "default-vault",
        "missing-desktop",
        "default-yaml",
        "core-backup",
        "default-core-backup",
        "backup-directory",
        "planned-backup-directory",
        "summary",
        "export",
        "yaml-source",
        "core-backup-source",
        "summary-source-dry-run",
        "export-source",
        "vault-source",
        "missing-vault-as-parent",
    ],
)
def test_cli_rejects_protected_path_collisions_before_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    target = tmp_path / "vault.age"
    backup = tmp_path / "recovery.snapshot"
    backup.write_text(_vault(tmp_path / "origin.age").export_backup(), encoding="utf-8")
    cli_args = _recovery_args(tmp_path, target, backup)
    options = dict(zip(cli_args[::2], cli_args[1::2], strict=True))
    options["--core-config"] = str(Path(options["--core-config"]).absolute())
    options["--core-backup"] = str(tmp_path / "config-backup.yaml")
    options["--summary-json"] = str(tmp_path / "report.json")
    switches: list[str] = []

    if case in {"default-vault", "missing-desktop", "planned-backup-directory"}:
        desktop = tmp_path / "desktop"
        target = desktop / "api_keys.vault"
        options["--desktop-root"] = str(desktop)
        options.pop("--secrets-output")
    elif case == "default-core-backup":
        core = tmp_path / "core.yaml"
        core.write_bytes(Path(options["--core-config"]).read_bytes())
        options["--core-config"] = str(core)
        options.pop("--core-backup")
        switches.append("--core-backup")
        target = core.with_suffix(".yaml.bak")
    elif case == "backup-directory":
        target = tmp_path / "config-copies" / "core.yaml"
        options["--core-backup"] = str(target.parent)

    if case == "planned-backup-directory":
        target = desktop / "logs" / "core.yaml"
        options["--secrets-output"] = str(target)
        options["--core-backup"] = str(target.parent)
    elif case not in {"default-vault", "missing-desktop"}:
        options["--secrets-output"] = str(target)

    if case not in {
        "missing",
        "dangling-link",
        "missing-desktop",
        "planned-backup-directory",
        "missing-vault-as-parent",
    }:
        _vault(target)
    if case in {"yaml", "missing", "default-vault", "missing-desktop"}:
        options["--output"] = str(target)
    elif case == "relative":
        monkeypatch.chdir(tmp_path)
        (tmp_path / "subdir").mkdir()
        options["--output"] = "./subdir/../vault.age"
    elif case == "home":
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        options["--output"] = "~/vault.age"
    elif case in {"symlink", "hardlink", "parent-link", "dangling-link"}:
        alias = tmp_path / "alias"
        try:
            if case == "hardlink":
                os.link(target, alias)
            else:
                alias.symlink_to(
                    target.parent if case == "parent-link" else target,
                    target_is_directory=case == "parent-link",
                )
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"Filesystem does not support this link: {type(exc).__name__}")
        options["--output"] = str(alias / target.name if case == "parent-link" else alias)
    elif case == "default-yaml":
        options.pop("--output")
        options["--core-config"] = str(target)
    elif case == "core-backup":
        options["--core-backup"] = str(target)
    elif case == "summary":
        options["--summary-json"] = str(target)
    elif case == "export":
        options["--secrets-backup"] = str(target)
    elif case == "yaml-source":
        options["--output"] = str(backup)
    elif case == "core-backup-source":
        options["--core-backup"] = str(backup)
    elif case == "summary-source-dry-run":
        options["--summary-json"] = str(backup)
        switches.append("--dry-run")
    elif case == "export-source":
        options["--secrets-backup"] = str(backup)
    elif case == "vault-source":
        options["--secrets-output"] = str(backup)
    elif case == "missing-vault-as-parent":
        options["--output"] = str(target / ".." / "profile.yaml")

    args = [part for option in options.items() for part in option] + switches
    original_vault = target.read_bytes() if target.exists() else None
    original_backup = backup.read_bytes()
    original_paths = sorted(tmp_path.rglob("*"))
    with monkeypatch.context() as guard:
        guard.setattr(stage6_preset_cli.PresetConfigService, "save", _unexpected_call)
        guard.setattr(stage6_preset_cli, "_create_backup", _unexpected_call)
        guard.setattr(stage6_preset_cli, "read_secret_backup", _unexpected_call)
        guard.setattr(file_storage, "_derive_key", _unexpected_call)
        guard.setattr(file_storage, "TemporaryDirectory", _unexpected_call)
        guard.setattr(Path, "mkdir", _unexpected_call)
        guard.setattr(Path, "write_text", _unexpected_call)
        with pytest.raises(SystemExit) as result:
            stage6_preset_cli.main(args)

    assert result.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Kolizja ścieżek" in captured.err
    assert "synthetic-passphrase" not in captured.err
    assert "synthetic-value" not in captured.err
    assert str(tmp_path) not in captured.err
    assert sorted(tmp_path.rglob("*")) == original_paths
    assert backup.read_bytes() == original_backup
    if original_vault is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == original_vault
        assert _vault_read(target) == "synthetic-value"


def test_cli_dry_run_ignores_inactive_aliases_but_writes_a_separate_report(tmp_path: Path) -> None:
    target = tmp_path / "vault.age"
    backup = tmp_path / "recovery.snapshot"
    backup.write_text(_vault(tmp_path / "origin.age").export_backup(), encoding="utf-8")
    _vault(target)
    original_vault = target.read_bytes()
    original_backup = backup.read_bytes()
    args = _recovery_args(tmp_path, target, backup)
    args[args.index("--output") + 1] = str(target)
    report = tmp_path / "report.json"

    assert (
        stage6_preset_cli.main(
            args
            + [
                "--core-backup",
                str(backup),
                "--secrets-backup",
                str(target),
                "--summary-json",
                str(report),
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(report.read_bytes())["dry_run"] is True
    assert target.read_bytes() == original_vault
    assert _vault_read(target) == "synthetic-value"
    assert backup.read_bytes() == original_backup


def test_cli_refuses_unresolvable_output_before_desktop_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "vault.age"
    _vault(target)
    original = target.read_bytes()
    backup = tmp_path / "recovery.snapshot"
    backup.write_text(_vault(tmp_path / "origin.age").export_backup(), encoding="utf-8")
    output = tmp_path / "output.yaml"
    desktop = tmp_path / "desktop"
    args = _recovery_args(tmp_path, target, backup) + ["--desktop-root", str(desktop)]
    resolve = Path.resolve

    def denied(path: Path, strict: bool = False) -> Path:
        if path == output:
            raise PermissionError("synthetic-private-system-detail")
        return resolve(path, strict=strict)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "resolve", denied)
        guard.setattr(Path, "mkdir", _unexpected_call)
        guard.setattr(Path, "write_text", _unexpected_call)
        guard.setattr(file_storage, "_derive_key", _unexpected_call)
        with pytest.raises(SystemExit) as result:
            stage6_preset_cli.main(args)
    assert result.value.code == 2
    error = capsys.readouterr().err
    assert "Nie można bezpiecznie ustalić ścieżek migracji." in error
    assert "synthetic-private-system-detail" not in error
    assert not desktop.exists()
    assert target.read_bytes() == original
    assert _vault_read(target) == "synthetic-value"


def test_cli_keeps_independent_yaml_write_when_disjoint_recovery_is_refused(tmp_path: Path) -> None:
    vault = tmp_path / "vault.age"
    _vault(vault)
    original = vault.read_bytes()
    backup = tmp_path / "recovery.snapshot"
    backup.write_text(
        _vault(tmp_path / "origin.age", "other-synthetic-phrase").export_backup(), encoding="utf-8"
    )
    backup_bytes = backup.read_bytes()
    copies = tmp_path / "copies"
    copies.mkdir()
    args = _recovery_args(tmp_path, vault, backup) + ["--core-backup", str(copies)]

    with pytest.raises(SecretStorageError, match="Nieprawidłowe hasło"):
        stage6_preset_cli.main(args)

    assert (tmp_path / "output.yaml").is_file()
    assert (copies / "core.yaml").read_bytes() == Path("config/core.yaml").read_bytes()
    assert vault.read_bytes() == original
    assert _vault_read(vault) == "synthetic-value"
    assert backup.read_bytes() == backup_bytes


@pytest.mark.parametrize("padding", [False, True], ids=["small", "at-limit"])
def test_cli_recovery_accepts_backup_within_byte_limit(tmp_path: Path, padding: bool) -> None:
    source = _vault(tmp_path / "source.age")
    target = tmp_path / "vault.age"
    backup = tmp_path / "backup.txt"
    encoded = source.export_backup().encode("ascii")
    if padding:
        encoded = encoded.ljust(file_storage.MAX_SECRET_BACKUP_BYTES, b" ")
    backup.write_bytes(encoded)
    assert stage6_preset_cli.main(_recovery_args(tmp_path, target, backup)) == 0
    assert _vault_read(target) == "synthetic-value"


@pytest.mark.parametrize("input_kind", ["one-byte-over", "large", "growing", "invalid-utf8"])
@pytest.mark.parametrize("existing", [False, True])
def test_cli_recovery_refuses_before_kdf_with_bounded_actual_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_kind: str, existing: bool
) -> None:
    vault_dir = tmp_path / "vaults"
    target = vault_dir / "vault.age"
    source = _vault(vault_dir / "source.age")
    if existing:
        _vault(target)
    before = target.read_bytes() if existing else None
    backup = tmp_path / "backup.txt"
    limit = file_storage.MAX_SECRET_BACKUP_BYTES
    encoded = source.export_backup().encode("ascii")
    size = {
        "one-byte-over": limit + 1,
        "large": limit * 4,
        "growing": limit,
        "invalid-utf8": 1,
    }[input_kind]
    backup.write_bytes(b"\xff" if input_kind == "invalid-utf8" else encoded.ljust(size, b" "))
    argv = _recovery_args(tmp_path, target, backup)
    before_files = set(vault_dir.iterdir())
    original_open = Path.open
    read_sizes: list[int] = []

    class ObservedReader:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def __enter__(self) -> ObservedReader:
            return self

        def __exit__(self, *args: object) -> None:
            self.handle.close()

        def read(self, length: int = -1) -> bytes:
            assert 0 < length <= limit + 1 - sum(read_sizes)
            if input_kind == "growing" and not read_sizes:
                assert backup.stat().st_size == limit
                with original_open(backup, "ab") as writer:
                    writer.write(b" ")
            data = self.handle.read(length)
            read_sizes.append(len(data))
            return data

    def tracked_open(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ):
        if path != backup:
            return original_open(path, mode, buffering, encoding, errors, newline)
        assert mode == "rb" and buffering == 0
        return ObservedReader(original_open(path, "rb", buffering=0))

    with monkeypatch.context() as guarded:
        guarded.setattr(Path, "open", tracked_open)
        guarded.setattr(file_storage, "_derive_key", _unexpected_call)
        guarded.setattr(file_storage.os, "replace", _unexpected_call)
        guarded.setattr(file_storage, "TemporaryDirectory", _unexpected_call)
        with pytest.raises(SecretStorageError) as refused:
            stage6_preset_cli.main(argv)
    assert sum(read_sizes) == (1 if input_kind == "invalid-utf8" else limit + 1)
    assert encoded.decode("ascii") not in str(refused.value)
    assert "synthetic-passphrase" not in str(refused.value)
    assert set(vault_dir.iterdir()) == before_files
    if existing:
        assert target.read_bytes() == before
        assert _vault_read(target) == "synthetic-value"
    else:
        assert not target.exists()


@pytest.mark.parametrize("input_kind", ["bytes", "ascii", "multibyte", "surrogate", "non-object"])
@pytest.mark.parametrize("existing", [False, True])
def test_recovery_api_refuses_invalid_input_before_kdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_kind: str, existing: bool
) -> None:
    target = tmp_path / "vault.age"
    if existing:
        _vault(target)
    before = target.read_bytes() if existing else None
    limit = file_storage.MAX_SECRET_BACKUP_BYTES
    backups: dict[str, str | bytes] = {
        "bytes": b" " * (limit + 1),
        "ascii": " " * (limit + 1),
        "multibyte": "é" * (limit // 2 + 1),
        "surrogate": "\udcff",
        "non-object": _encode([]),
    }

    with monkeypatch.context() as guarded:
        guarded.setattr(file_storage, "_derive_key", _unexpected_call)
        guarded.setattr(file_storage.os, "replace", _unexpected_call)
        with pytest.raises(SecretStorageError):
            EncryptedFileSecretStorage.recover_from_backup(
                target, "synthetic-passphrase", backups[input_kind]
            )
    assert sorted(tmp_path.iterdir()) == ([target] if existing else [])
    if existing:
        assert target.read_bytes() == before
        assert _vault_read(target) == "synthetic-value"


def test_recovery_accepts_raw_utf8_json_at_byte_limit(tmp_path: Path) -> None:
    source_path = tmp_path / "source.age"
    _vault(source_path)
    document = source_path.read_text(encoding="utf-8")
    # Unicode whitespace is stripped before interpreting the JSON.
    padded = document + " " * (file_storage.MAX_SECRET_BACKUP_BYTES - len(document) - 2) + " "
    path = tmp_path / "vault.age"
    EncryptedFileSecretStorage.recover_from_backup(path, "synthetic-passphrase", padded)
    assert _vault_read(path) == "synthetic-value"


def test_export_refuses_snapshot_larger_than_recovery_limit(tmp_path: Path) -> None:
    path = tmp_path / "vault.age"
    storage = _vault(path)
    value = "a" * (file_storage.MAX_SECRET_BACKUP_BYTES // 2)
    storage.set_secret("large", value)
    before = path.read_bytes()
    with pytest.raises(SecretStorageError, match="przekracza limit"):
        storage.export_backup()
    assert path.read_bytes() == before
    assert EncryptedFileSecretStorage(path, "synthetic-passphrase").get_secret("large") == value


@pytest.mark.parametrize(
    ("field", "iterations"),
    [
        ("missing", 390_000),
        ("null", 390_000),
        ("default", 390_000),
        ("min", 1),
        ("max", 1_000_000),
        ("text", 1),
    ],
)
def test_kdf_accepts_supported_backup_formats(tmp_path: Path, field: str, iterations: int) -> None:
    source_path = tmp_path / "source.age"
    source = EncryptedFileSecretStorage(source_path, "synthetic-passphrase", iterations=iterations)
    source.set_secret("fixture", "synthetic-value")
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if field == "missing":
        del payload["iterations"]
    elif field == "null":
        payload["iterations"] = None
    elif field == "text":
        payload["iterations"] = " +0001 "
    path = tmp_path / "target.age"
    restored = EncryptedFileSecretStorage.recover_from_backup(
        path, "synthetic-passphrase", _encode(payload)
    )
    assert restored.iterations == iterations
    assert restored.get_secret("fixture") == "synthetic-value"
    assert _vault_read(path) == "synthetic-value"


@pytest.mark.parametrize(
    "invalid",
    [-1, 0, 1_000_001, 10**80, True, False, 1.0, 1.9, "", "1.0", "1000001", [], {}],
    ids=[
        "negative",
        "zero",
        "above-max",
        "large-int",
        "true",
        "false",
        "integral-float",
        "fraction",
        "empty-text",
        "decimal-text",
        "above-max-text",
        "list",
        "object",
    ],
)
def test_invalid_kdf_cost_is_refused_by_recovery_and_existing_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: object
) -> None:
    existing = tmp_path / "existing.age"
    _vault(existing)
    original = existing.read_bytes()
    absent = tmp_path / "absent" / "vault.age"
    payload = json.loads(original)
    payload["iterations"] = invalid
    malformed = tmp_path / "malformed.age"
    malformed.write_text(json.dumps(payload), encoding="utf-8")
    malformed_original = malformed.read_bytes()

    with monkeypatch.context() as guarded:
        guarded.setattr(file_storage, "_derive_key", _unexpected_call)
        guarded.setattr(file_storage.hashlib, "pbkdf2_hmac", _unexpected_call)
        guarded.setattr(file_storage.os, "replace", _unexpected_call)
        guarded.setattr(file_storage, "TemporaryDirectory", _unexpected_call)
        for path in (existing, absent):
            with pytest.raises(SecretStorageError, match="PBKDF2"):
                EncryptedFileSecretStorage.recover_from_backup(
                    path, "synthetic-passphrase", _encode(payload)
                )
        with pytest.raises(SecretStorageError, match="PBKDF2"):
            EncryptedFileSecretStorage(malformed, "synthetic-passphrase")

    assert existing.read_bytes() == original
    assert _vault_read(existing) == "synthetic-value"
    assert malformed.read_bytes() == malformed_original
    assert sorted(tmp_path.iterdir()) == [existing, malformed]


def test_rejected_kdf_cost_cannot_create_or_rotate_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "vault.age"
    storage = _vault(target)
    before = target.read_bytes()
    new_path = tmp_path / "new" / "vault.age"
    too_many = file_storage.MAX_PBKDF2_ITERATIONS + 1
    args = _recovery_args(tmp_path, new_path, tmp_path / "unused.txt")
    index = args.index("--secrets-recover-from")
    args[index : index + 2] = ["--secrets-rotate-iterations", str(too_many)]
    files_before = set(tmp_path.iterdir())

    with monkeypatch.context() as guarded:
        guarded.setattr(file_storage, "_derive_key", _unexpected_call)
        with pytest.raises(SecretStorageError, match="PBKDF2"):
            EncryptedFileSecretStorage(new_path, "synthetic-passphrase", iterations=too_many)
        with pytest.raises(SecretStorageError, match="PBKDF2"):
            storage.rotate_passphrase("synthetic-new-passphrase", iterations=too_many)
        with pytest.raises(SystemExit) as error:
            stage6_preset_cli.main(args)
    assert error.value.code == 2
    assert set(tmp_path.iterdir()) == files_before
    assert target.read_bytes() == before
    assert storage.iterations == 1
    assert storage.get_secret("fixture") == _vault_read(target) == "synthetic-value"
    storage.set_secret("after", "still-writable")
    reopened = EncryptedFileSecretStorage(target, "synthetic-passphrase")
    assert reopened.get_secret("after") == "still-writable"
