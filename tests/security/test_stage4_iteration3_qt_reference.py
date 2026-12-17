"""Check presence and consistency of authenticated differential reference fields."""

import json

import pytest

from bot_core.security.signing import build_hmac_signature
from core.update.publication import PublicationError
from tests.update.test_qt_offline_update import _KEY, _install, _key_file, _package, _state


@pytest.fixture
def signed_packages(tmp_path):
    key = _key_file(tmp_path / "trusted-key")
    base = _package(tmp_path / "packages/base", name="base")
    patch = _package(tmp_path / "packages/patch", version="2", kind="diff")
    return key, base, patch


def _patch_reference(patch, references):
    manifest_path = patch / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    del manifest["signature"]
    locations = {
        "manifest": manifest,
        "metadata": manifest.setdefault("metadata", {}),
        "artifact": manifest["artifacts"][0],
    }
    for location, fields in references.items():
        locations[location].update(fields)
    manifest["signature"] = build_hmac_signature(manifest, key=_KEY)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    "references",
    [
        {"artifact": {"base_id": "base@1"}},
        {"manifest": {"baseId": "base"}, "metadata": {"base_version": "1"}},
        {"manifest": {"base_id": "base@1"}, "artifact": {"baseVersion": "1"}},
    ],
    ids=["combined", "split", "optional-absent"],
)
def test_valid_reference_installs_with_optional_fields_absent(
    tmp_path, signed_packages, references
):
    key, base, patch = signed_packages
    _patch_reference(patch, references)
    active = _install(patch, tmp_path, key, base_dir=base)
    assert _state(active)[0]["baseVersion"] == "1"
    assert (active / "base_1.tar").read_bytes() == (base / "payload.tar").read_bytes()


@pytest.mark.parametrize("location", ["manifest", "metadata", "artifact"])
@pytest.mark.parametrize("field", ["baseId", "base_id", "baseVersion", "base_version"])
@pytest.mark.parametrize(
    "value", [None, "", 42, "mismatch"], ids=["null", "empty", "wrong-type", "conflict"]
)
def test_all_present_fields_must_be_valid_before_publication(
    tmp_path, signed_packages, location, field, value
):
    key, base, patch = signed_packages
    complete_ref = {"baseId" if field == "base_id" else "base_id": "base@1"}
    complete_location = "artifact" if location == "manifest" else "manifest"
    _patch_reference(patch, {location: {field: value}, complete_location: complete_ref})

    active = tmp_path / "active"
    active.mkdir()
    contents = {".installed-updates.json": b'{"installed": []}', "operator": b"private fixture"}
    for name, previous in contents.items():
        (active / name).write_bytes(previous)
    with pytest.raises(PublicationError, match="metadanych|Sprzeczne"):
        _install(patch, tmp_path, key, base_dir=base)
    assert {path.name: path.read_bytes() for path in active.iterdir()} == contents
