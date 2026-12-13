from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest

from bot_core.security.signing import build_hmac_signature
from core.update.offline_updater import import_offline_package
from core.update.publication import PublicationError
from core.update.qt_installer import install_qt_update, remove_qt_update_record
from core.update.trusted_key import TrustedUpdateKeyError, read_trusted_hmac_key
from deploy.packaging.offline_package import build_offline_package
from scripts import update_package
from tests.update.protected_fixture import write_test_key


pytestmark = pytest.mark.skipif(os.name == "nt", reason="Synthetic fixtures use POSIX file modes")
_KEY = b"synthetic-qt-update-key"
_WRONG = b"synthetic-different-key"
_DEVICE = "synthetic-device-binding"


def _key_file(path: Path, content: bytes | None = None) -> Path:
    return write_test_key(path, b"hex:" + _KEY.hex().encode() if content is None else content)


def _tar(path: Path, files: dict[str, bytes], *, dot: bool = False) -> bytes:
    with tarfile.open(path, "w") as archive:
        if dot:
            folder = tarfile.TarInfo(".")
            folder.type = tarfile.DIRTYPE
            archive.addfile(folder)
        for name, content in files.items():
            member = tarfile.TarInfo(f"./{name}" if dot else name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path.read_bytes()


def _package(
    target: Path,
    *,
    name: str = "demo",
    version: str = "1",
    key: bytes | None = _KEY,
    signature_file: bool = False,
    kind: str = "full",
    fields: Mapping[str, object] | None = None,
    files: dict[str, bytes] | None = None,
) -> Path:
    target.mkdir(parents=True)
    payload_name = "patch.tar" if kind == "diff" else "payload.tar"
    payload = _tar(target / payload_name, files or {"model": b"verified"}, dot=True)
    artifact = {
        "path": payload_name,
        "type": kind,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sha384": hashlib.sha384(payload).hexdigest(),
    }
    manifest = {"id": name, "version": version, "artifacts": [artifact], **(fields or {})}
    if key is not None:
        signature = build_hmac_signature(
            manifest, key=key, algorithm="HMAC-SHA384" if signature_file else "HMAC-SHA256"
        )
        manifest["signature"] = signature
        if signature_file:
            (target / "manifest.sig").write_text(
                json.dumps({"signature": signature}), encoding="utf-8"
            )
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target


def _install(
    package: Path,
    tmp_path: Path,
    key: Path,
    *,
    expected_id: str = "demo",
    base_dir: Path | None = None,
    legacy: Path | None = None,
    evidence: Path | None = None,
) -> Path:
    dest = tmp_path / "active"
    install_qt_update(
        package,
        packages_root=tmp_path / "packages",
        install_dir=dest,
        key_file=key,
        fingerprint=_DEVICE,
        expected_id=expected_id,
        base_directory=base_dir,
        legacy_state_file=legacy,
        tpm_evidence=evidence,
    )
    return dest


def _state(active: Path) -> list[dict[str, object]]:
    return cast(
        list[dict[str, object]],
        json.loads((active / ".installed-updates.json").read_bytes())["installed"],
    )


@pytest.mark.parametrize("signature_file", [False, True])
def test_signed_qt_full_package_and_legacy_state_migration(
    tmp_path: Path, signature_file: bool
) -> None:
    key = _key_file(tmp_path / "trusted-key")
    package = _package(tmp_path / "packages/demo-1", signature_file=signature_file)
    legacy = tmp_path / "state.json"
    previous = b'{"installed":[{"id":"another","version":"0"}]}'
    legacy.write_bytes(previous)
    active = _install(package, tmp_path, key, legacy=legacy)
    assert (active / "demo_1.tar").read_bytes() == (package / "payload.tar").read_bytes()
    assert [item["id"] for item in _state(active)] == ["another", "demo"]
    assert legacy.read_bytes() == previous

    remove_qt_update_record("demo", install_dir=active, key_file=key, legacy_state_file=legacy)
    assert [item["id"] for item in _state(active)] == ["another"]
    assert (active / "demo_1.tar").is_file()


def test_qt_accepts_existing_signed_import(tmp_path: Path) -> None:
    key = _key_file(tmp_path / "trusted-key")
    source = tmp_path / "source"
    source.mkdir()
    (source / "asset").write_bytes(b"verified")
    archive = build_offline_package(
        package_id="demo",
        version="1",
        payload_dir=source,
        output_path=tmp_path / "bundle.dudzianpkg",
        fingerprint=_DEVICE,
        signing_key=_KEY,
    )
    package = import_offline_package(
        archive, tmp_path / "packages", expected_fingerprint=_DEVICE, hmac_key=_KEY
    )
    assert (_install(package.target_directory, tmp_path, key) / "demo_1.tar").exists()


@pytest.mark.parametrize("created_at", [{}, {"created_at": None}])
def test_qt_authenticates_legacy_import_with_generated_display_date(
    tmp_path: Path, created_at: dict[str, object]
) -> None:
    key = _key_file(tmp_path / "trusted-key")
    package = _package(tmp_path / "packages/demo-1", fields=created_at)
    file = package / "manifest.json"
    signed = json.loads(file.read_bytes())
    (package / "manifest.sig").write_text(json.dumps(signed["signature"]), encoding="utf-8")
    signed["signature"] = "synthetic-legacy-display-value"
    signed["created_at"] = "display-only-timestamp"
    file.write_text(json.dumps(signed), encoding="utf-8")
    active = _install(package, tmp_path, key)
    metadata = _state(active)[0]["metadata"]
    assert isinstance(metadata, dict) and metadata.get("created_at") is None


@pytest.mark.parametrize(
    "material",
    [
        b"",
        b"hex:GG",
        b"base64:*",
        b"utf8:\xff",
        b"x" * 4097,
        b"utf8: \n",
        b"utf8:one\nsecond",
        b"unknown:raw",
    ],
)
def test_qt_refuses_invalid_key_format_before_publication(tmp_path: Path, material: bytes) -> None:
    key = _key_file(tmp_path / "trusted-key", material)
    package = _package(tmp_path / "packages/demo-1")
    with pytest.raises(TrustedUpdateKeyError):
        _install(package, tmp_path, key)
    assert not (tmp_path / "active").exists()


@pytest.mark.parametrize(
    "condition", ["missing", "open-mode", "link", "hardlink", "untrusted-parent"]
)
def test_qt_requires_protected_key_file(tmp_path: Path, condition: str) -> None:
    package = _package(tmp_path / "packages/demo-1")
    key = tmp_path / "key"
    if condition != "missing":
        _key_file(key)
    if condition == "open-mode":
        key.chmod(0o644)
    if condition in {"link", "hardlink"}:
        alias = tmp_path / "key-alias"
        if condition == "link":
            alias.symlink_to(key)
        else:
            os.link(key, alias)
        key = alias
    if condition == "untrusted-parent":
        weak = tmp_path / "weak"
        weak.mkdir(mode=0o777)
        weak.chmod(0o777)
        key = key.rename(weak / "key")
    with pytest.raises(TrustedUpdateKeyError):
        _install(package, tmp_path, key)
    assert not (tmp_path / "active").exists()


@pytest.mark.parametrize(
    "condition",
    [
        "missing-signature",
        "wrong-key",
        "invalid-signature",
        "tampered-content",
        "unlisted-payload",
        "mismatched-fingerprint",
        "key-in-package",
        "tpm-mismatch",
        "wrong-id",
    ],
)
def test_qt_refuses_before_active_mutation(tmp_path: Path, condition: str) -> None:
    key = _key_file(tmp_path / "key")
    signature = (
        None if condition == "missing-signature" else _WRONG if condition == "wrong-key" else _KEY
    )
    fields = {"fingerprint": "different"} if condition == "mismatched-fingerprint" else {}
    package = _package(tmp_path / "packages/demo-1", key=signature, fields=fields)
    if condition == "invalid-signature":
        path = package / "manifest.json"
        doc = json.loads(path.read_bytes())
        doc["signature"]["value"] = "invalid"
        path.write_text(json.dumps(doc), encoding="utf-8")
    if condition == "tampered-content":
        (package / "payload.tar").write_bytes(b"different")
    if condition == "unlisted-payload":
        (package / "payload.tar").rename(package / "unlisted.tar")
    if condition == "key-in-package":
        key = key.rename(package / "key")
    evidence = None
    if condition == "tpm-mismatch":
        evidence = tmp_path / "tpm"
        evidence.write_bytes(b"different")
    target = tmp_path / "active"
    target.mkdir()
    old = target / "demo_1.tar"
    old.write_bytes(b"OLD")
    expected_id = "different" if condition == "wrong-id" else "demo"
    with pytest.raises((PublicationError, OSError)):
        _install(package, tmp_path, key, expected_id=expected_id, evidence=evidence)
    assert old.read_bytes() == b"OLD"
    assert sorted(path.name for path in target.iterdir()) == ["demo_1.tar"]
    assert not list(tmp_path.glob(".qt-update-*"))


@pytest.mark.parametrize("auto_resolve", [False, True])
def test_qt_authenticates_base_and_publishes_differential_archive(
    tmp_path: Path, auto_resolve: bool
) -> None:
    key = _key_file(tmp_path / "trusted-key")
    base = _package(
        tmp_path / "packages/base-1",
        name="base",
        files={"model": b"old", "obsolete": b"old", "keep": b"kept"},
    )
    patch = _package(
        tmp_path / "packages/demo-2",
        version="2",
        kind="diff",
        files={"model": b"updated"},
        fields={"baseId": "base@1", "differential": True, "removals": ["obsolete"]},
    )
    active = _install(patch, tmp_path, key, base_dir=None if auto_resolve else base)
    with tarfile.open(active / "demo_2.tar") as merged:
        assert sorted(merged.getnames()) == ["keep", "model"]
        merged_model = merged.extractfile("model")
        assert merged_model is not None and merged_model.read() == b"updated"
    assert (active / "demo_2.patch").exists()
    assert _state(active)[0]["baseId"] == "base"


@pytest.mark.parametrize("issue", ["base-signature", "base-version"])
def test_qt_refuses_wrong_differential_base(tmp_path: Path, issue: str) -> None:
    key = _key_file(tmp_path / "trusted-key")
    base = _package(
        tmp_path / "packages/base",
        name="base",
        key=_WRONG if issue == "base-signature" else _KEY,
        version="2" if issue == "base-version" else "1",
    )
    patch = _package(
        tmp_path / "packages/patch",
        kind="diff",
        fields={"baseId": "base@1"},
    )
    with pytest.raises(PublicationError, match="podpis|łatki"):
        _install(patch, tmp_path, key, base_dir=base)
    assert not (tmp_path / "active").exists()


def test_qt_restores_archive_and_state_after_publication_error(tmp_path: Path, monkeypatch) -> None:
    key = _key_file(tmp_path / "trusted-key")
    old = _package(tmp_path / "packages/demo-1")
    new = _package(tmp_path / "packages/demo-2", version="2")
    active = _install(old, tmp_path, key)
    state = (active / ".installed-updates.json").read_bytes()
    rename = Path.rename

    def fail_publish(source, target):
        if source.name == "prepared":
            raise OSError("synthetic publication error")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publication error"):
        _install(new, tmp_path, key)
    assert (active / ".installed-updates.json").read_bytes() == state
    assert (active / "demo_1.tar").exists()
    assert not (active / "demo_2.tar").exists()


def test_qt_cli_and_builder_use_key_file_without_echoing_secret(tmp_path: Path, capsys) -> None:
    key = _key_file(tmp_path / "trusted-key", b"utf8:" + _KEY)
    source = tmp_path / "payload.tar"
    _tar(source, {"model": b"fixture"})
    package = tmp_path / "packages/demo"
    assert (
        update_package.main(
            [
                "build",
                "--output-dir",
                str(package),
                "--package-id",
                "demo",
                "--version",
                "1",
                "--platform",
                "linux",
                "--runtime",
                "desktop",
                "--payload",
                str(source),
                "--key-file",
                str(key),
                "--key-id",
                "synthetic-key-id",
            ]
        )
        == 0
    )
    assert _KEY.decode() not in capsys.readouterr().out
    assert (
        update_package.main(["verify", "--package-dir", str(package), "--key-file", str(key)]) == 0
    )
    assert json.loads(capsys.readouterr().out)["signature_verified"] is True
    args = [
        sys.executable,
        "-m",
        "scripts.qt_offline_update",
        "install",
        "--packages-root",
        str(package.parent),
        "--package-dir",
        str(package),
        "--install-dir",
        str(tmp_path / "active"),
        "--fingerprint",
        _DEVICE,
        "--package-id",
        "demo",
    ]
    without_key = subprocess.run(args, capture_output=True, timeout=30, check=False)
    assert without_key.returncode == 2
    assert not (tmp_path / "active").exists()
    with_key = subprocess.run(
        [*args, "--key-file", str(key)], capture_output=True, timeout=30, check=True
    )
    assert _KEY not in with_key.stdout + with_key.stderr
    assert (tmp_path / "active" / "demo_1.tar").exists()


def test_qt_protected_key_supports_explicit_base64_encoding(tmp_path: Path) -> None:
    import base64

    key = _key_file(tmp_path / "key", b"base64:" + base64.b64encode(_KEY) + b"\r\n")
    assert read_trusted_hmac_key(key) == _KEY


def test_qt_key_read_error_is_redacted_before_publication(tmp_path: Path, monkeypatch) -> None:
    key = _key_file(tmp_path / "key")
    package = _package(tmp_path / "packages/demo-1")
    marker = "synthetic-read-error-marker"

    def refused(*args, **kwargs):
        raise OSError(marker)

    monkeypatch.setattr("core.update.trusted_key.open", refused, raising=False)
    with pytest.raises(TrustedUpdateKeyError, match="bezpiecznie odczytać") as error:
        _install(package, tmp_path, key)
    assert marker not in str(error.value)
    assert not (tmp_path / "active").exists()


def test_qt_installs_signed_diff_from_desktop_package_producer(tmp_path: Path) -> None:
    from scripts.build.prepare_update_package import create_update_package

    key = _key_file(tmp_path / "trusted-key")
    base_tree = tmp_path / "base-tree"
    target_tree = tmp_path / "target-tree"
    base_tree.mkdir()
    target_tree.mkdir()
    (base_tree / "model").write_bytes(b"OLD")
    (base_tree / "obsolete").write_bytes(b"OLD ITEM")
    (target_tree / "model").write_bytes(b"NEW")
    packages = tmp_path / "packages"
    base = create_update_package(
        base_dir=None,
        target_dir=base_tree,
        output_dir=packages,
        package_id="demo",
        version="1",
        platform="linux",
        runtime="desktop",
        signing_key_file=key,
        signing_key_id="producer",
    )
    patch = create_update_package(
        base_dir=base_tree,
        target_dir=target_tree,
        output_dir=packages,
        package_id="demo",
        version="2",
        platform="linux",
        runtime="desktop",
        base_id="demo@1",
        signing_key_file=key,
        signing_key_id="producer",
    )
    active = _install(patch, tmp_path, key, base_dir=base)
    with tarfile.open(active / "demo_2.tar") as merged:
        assert merged.getnames() == ["base-tree", "base-tree/model"]
        model = merged.extractfile("base-tree/model")
        assert model is not None and model.read() == b"NEW"


def test_qt_installs_pipeline_zip_delta_from_verified_bytes(tmp_path: Path) -> None:
    import zipfile

    key = _key_file(tmp_path / "trusted-key")
    base = _package(
        tmp_path / "packages/base", name="base", files={"model": b"OLD", "extra": b"OLD"}
    )
    patch = tmp_path / "packages/demo"
    (patch / "delta").mkdir(parents=True)
    archive = patch / "delta/patch.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("model", b"NEW")
        output.writestr(
            "delta.json",
            json.dumps({"base_version": "1", "target_version": "2", "removed_files": ["extra"]}),
        )
    contents = archive.read_bytes()
    document = {
        "id": "demo",
        "version": "2",
        "artifacts": [
            {
                "path": "delta/patch.zip",
                "type": "diff",
                "base_id": "base@1",
                "size": len(contents),
                "sha256": hashlib.sha256(contents).hexdigest(),
            }
        ],
    }
    document["signature"] = build_hmac_signature(document, key=_KEY)
    (patch / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    active = _install(patch, tmp_path, key, base_dir=base)
    with tarfile.open(active / "demo_2.tar") as merged:
        assert merged.getnames() == ["model"]
        model = merged.extractfile("model")
        assert model is not None and model.read() == b"NEW"


@pytest.mark.parametrize(
    "fields",
    [
        {"baseId": "base"},
        {"base_id": "1"},
        {"baseId": "base-1"},
        {"baseId": "base@1", "metadata": {"base_version": "2"}},
        {"baseId": "base@1", "base_id": "other@1"},
    ],
)
def test_qt_patch_rejects_unsigned_identity_components(tmp_path, fields):
    key = _key_file(tmp_path / "trusted-key")
    base = _package(tmp_path / "packages/base", name="base")
    patch = _package(tmp_path / "packages/patch", version="2", kind="diff", fields=fields)
    active = tmp_path / "active"
    active.mkdir()
    state = active / ".installed-updates.json"
    state.write_bytes(b'{"installed": []}')
    marker = active / "operator"
    marker.write_bytes(b"old")
    with pytest.raises(PublicationError, match="tożsamości|Sprzeczne"):
        _install(patch, tmp_path, key, base_dir=base)
    assert state.read_bytes() == b'{"installed": []}'
    assert marker.read_bytes() == b"old"
    assert sorted(path.name for path in active.iterdir()) == [state.name, marker.name]


@pytest.mark.parametrize("selection", ["auto", "exact", "wrong-version", "wrong-id", "duplicate"])
def test_qt_base_selection_is_bound_to_signed_id_and_version(tmp_path, selection):
    key = _key_file(tmp_path / "trusted-key")
    base = _package(tmp_path / "packages/base-1", name="base", files={"unchanged": b"base 1"})
    newer = _package(tmp_path / "packages/base-2", name="base", version="2")
    other = _package(tmp_path / "packages/other-1", name="other")
    patch = _package(
        tmp_path / "packages/patch",
        version="3",
        kind="diff",
        fields={"baseId": "base", "metadata": {"base_version": "1"}},
    )
    selected = {"exact": base, "wrong-version": newer, "wrong-id": other}.get(selection)
    if selection == "duplicate":
        _package(tmp_path / "packages/duplicate", name="base")
        selected = base
    if selection in {"wrong-version", "wrong-id", "duplicate"}:
        with pytest.raises(PublicationError, match="podpisanej łatki|jednoznacznego"):
            _install(patch, tmp_path, key, base_dir=selected)
        assert not (tmp_path / "active").exists()
        return
    active = _install(patch, tmp_path, key, base_dir=selected)
    assert (active / "base_1.tar").read_bytes() == (base / "payload.tar").read_bytes()
    with tarfile.open(active / "demo_3.tar") as merged:
        with merged.extractfile("unchanged") as retained:
            assert retained.read() == b"base 1"
    assert _state(active)[0]["baseVersion"] == "1"


@pytest.mark.parametrize("existing", ["missing", "same", "different", "publish-error"])
def test_qt_retains_only_the_verified_base_bytes(tmp_path, monkeypatch, existing):
    key = _key_file(tmp_path / "trusted-key")
    base = _package(tmp_path / "packages/base", name="base")
    patch = _package(
        tmp_path / "packages/patch",
        version="2",
        kind="diff",
        fields={"base_id": "base@1"},
    )
    active = tmp_path / "active"
    active.mkdir()
    verified_bytes = (base / "payload.tar").read_bytes()
    stored = active / "base_1.tar"
    state = active / ".installed-updates.json"
    state.write_bytes(b'{"installed": []}')
    if existing in {"same", "different"}:
        content = verified_bytes if existing == "same" else b"operator file"
        stored.write_bytes(content)
    if existing == "different":
        with pytest.raises(PublicationError, match="Istniejące archiwum bazy"):
            _install(patch, tmp_path, key)
        assert stored.read_bytes() == b"operator file"
        assert state.read_bytes() == b'{"installed": []}'
    elif existing == "publish-error":
        rename = Path.rename

        def fail_publish(source, destination):
            if source.name == "prepared":
                raise OSError("controlled publication error")
            return rename(source, destination)

        monkeypatch.setattr(Path, "rename", fail_publish)
        with pytest.raises(OSError, match="controlled publication error"):
            _install(patch, tmp_path, key)
        assert not stored.exists()
        assert state.read_bytes() == b'{"installed": []}'
    else:
        _install(patch, tmp_path, key)
        assert stored.read_bytes() == verified_bytes
        assert (active / "demo_2.patch").read_bytes() == (patch / "patch.tar").read_bytes()
        assert (active / "demo_2.tar").is_file()
        assert _state(active)[0]["baseVersion"] == "1"
        return
    assert not (active / "demo_2.patch").exists()
    assert not (active / "demo_2.tar").exists()


def test_qt_consumes_signed_delta_from_packaging_pipeline(tmp_path):
    from deploy.packaging.pipeline import DeltaUpdateBuilder, PackagingContext, UpdatePackageBuilder

    key_file = _key_file(tmp_path / "trusted-key")
    builder = UpdatePackageBuilder(
        output_dir=tmp_path / "packages", package_id="demo", runtime="desktop", signing_key=_KEY
    )
    base_dir, current_dir = tmp_path / "base", tmp_path / "current"
    base_dir.mkdir()
    current_dir.mkdir()
    (base_dir / "model").write_bytes(b"old")
    (base_dir / "obsolete").write_bytes(b"remove")
    (current_dir / "model").write_bytes(b"new")
    base_manifest = {
        "bundle": "fixture",
        "platform": "linux",
        "version": "1",
        "files": [
            {"path": "model", "sha384": hashlib.sha384(b"old").hexdigest()},
            {"path": "obsolete", "sha384": hashlib.sha384(b"remove").hexdigest()},
        ],
    }
    manifest_path = base_dir / "manifest.json"
    manifest_path.write_text(json.dumps(base_manifest))
    builder.build(PackagingContext(base_dir, tmp_path / "base.zip", base_manifest), [], [])
    current = {
        **base_manifest,
        "version": "2",
        "files": [{"path": "model", "sha384": hashlib.sha384(b"new").hexdigest()}],
    }
    context = PackagingContext(current_dir, tmp_path / "current.zip", current)
    deltas = DeltaUpdateBuilder(base_manifests=[base_dir], output_dir=tmp_path / "deltas").build(
        context
    )
    patch = builder.build(context, deltas, [])[0]
    active = tmp_path / "active"
    install_qt_update(
        patch.manifest_path.parent,
        packages_root=tmp_path / "packages",
        install_dir=active,
        key_file=key_file,
        fingerprint=_DEVICE,
        expected_id="demo",
        expected_version="2",
        expected_base_id="demo",
        expected_base_version="1",
    )
    with tarfile.open(active / "demo_2.tar") as merged:
        assert "obsolete" not in merged.getnames()
        with merged.extractfile("model") as model:
            assert model.read() == b"new"
    assert _state(active)[0]["baseVersion"] == "1"
