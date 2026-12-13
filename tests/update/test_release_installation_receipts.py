from __future__ import annotations

import json
import shutil

import pytest

from core.update.installer import create_release_archive, install_release_archive
from core.update.publication import PublicationError

_RECEIPT = ".offline-release-inventory.json"


@pytest.fixture
def releases(tmp_path):
    key = b"fixture release key"
    old = tmp_path / "old"
    new = tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
    (old / "retired").write_bytes(b"old")
    (old / "modified").write_bytes(b"old")
    (new / "current").write_bytes(b"new")
    return key, *(
        create_release_archive(
            version=source.name,
            output_path=tmp_path / f"{source.name}.tgz",
            models_dir=source,
            strategies_dir=source,
            signing_key=key,
        )
        for source in (old, new)
    )


@pytest.mark.parametrize(
    "receipt_format", ["authenticated", "modified", "legacy", "broken", "missing"]
)
def test_receipt_migration(receipt_format, tmp_path, releases):
    key, old, new = releases
    models, strategies = tmp_path / "models", tmp_path / "strategies"
    install_release_archive(
        old, signing_key=key, models_target=models, strategies_target=strategies
    )
    (models / "operator").write_bytes(b"operator data")
    (models / "modified").write_bytes(b"locally modified")
    receipt = models / _RECEIPT
    if receipt_format == "modified":
        envelope = json.loads(receipt.read_bytes())
        envelope["installation"]["release_sha256"] = "0" * 64
        receipt.write_text(json.dumps(envelope))
    elif receipt_format == "legacy":
        receipt.write_text(
            json.dumps(json.loads(receipt.read_bytes())["installation"]["artifacts"])
        )
    elif receipt_format == "broken":
        receipt.write_bytes(b"{")
    elif receipt_format == "missing":
        receipt.unlink()
    old_strategies = (strategies / _RECEIPT).read_bytes()

    install_release_archive(new, signing_key=key, models_target=models, strategies_target=None)

    assert (models / "retired").exists() is (receipt_format != "authenticated")
    assert (models / "modified").read_bytes() == b"locally modified"
    assert (models / "operator").read_bytes() == b"operator data"
    assert (models / "current").read_bytes() == b"new"
    assert (strategies / "retired").read_bytes() == b"old"
    assert (strategies / _RECEIPT).read_bytes() == old_strategies


def test_receipt_applies_only_to_the_published_directory(tmp_path, releases):
    key, old, new = releases
    models, copied = tmp_path / "models", tmp_path / "copy"
    install_release_archive(old, signing_key=key, models_target=models)
    shutil.copytree(models, copied)
    install_release_archive(new, signing_key=key, models_target=copied)
    assert (copied / "retired").read_bytes() == b"old"


def test_explicit_previous_must_match_authenticated_receipt(tmp_path, releases):
    key, old, new = releases
    models, strategies = tmp_path / "models", tmp_path / "strategies"
    install_release_archive(
        old, signing_key=key, models_target=models, strategies_target=strategies
    )
    before = [(target / _RECEIPT).read_bytes() for target in (models, strategies)]
    with pytest.raises(PublicationError, match="sprzeczne"):
        install_release_archive(
            new,
            signing_key=key,
            models_target=models,
            strategies_target=strategies,
            previous_release=new,
        )
    for target, prior_receipt in zip((models, strategies), before, strict=True):
        assert (target / _RECEIPT).read_bytes() == prior_receipt
        assert (target / "retired").read_bytes() == b"old"
        assert not (target / "current").exists()


def test_new_key_preserves_files_without_verifiable_ownership(tmp_path, releases):
    key, old, _ = releases
    models, strategies = tmp_path / "models", tmp_path / "strategies"
    install_release_archive(
        old, signing_key=key, models_target=models, strategies_target=strategies
    )
    rotated_key = b"fixture rotated key"
    current = create_release_archive(
        version="post-rotation",
        output_path=tmp_path / "rotated.tgz",
        models_dir=tmp_path / "new",
        strategies_dir=tmp_path / "new",
        signing_key=rotated_key,
    )
    install_release_archive(
        current, signing_key=rotated_key, models_target=models, strategies_target=strategies
    )
    for target in (models, strategies):
        assert (target / "retired").read_bytes() == b"old"
        assert (target / "current").read_bytes() == b"new"
