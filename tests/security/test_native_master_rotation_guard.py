"""Native master rotation requires a transaction and recovery ceremony."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from bot_core.security.base import SecretStorageError
from bot_core.security.keyring_storage import KeyringSecretStorage


class _SyntheticNativeBackend:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], str] = {}
        self.fail_secret_write = False
        self.calls = 0

    def get_password(self, service: str, key: str) -> str | None:
        self.calls += 1
        return self.records.get((service, key))

    def set_password(self, service: str, key: str, value: str) -> None:
        self.calls += 1
        if self.fail_secret_write and key == "fixture":
            raise SecretStorageError("synthetic native write failure")
        self.records[(service, key)] = value


def _synthetic_storage(
    index: Path,
) -> tuple[KeyringSecretStorage, _SyntheticNativeBackend]:
    storage = object.__new__(KeyringSecretStorage)
    backend = _SyntheticNativeBackend()
    storage._keyring = backend
    storage._service_name = "synthetic-service"
    storage._hwid_provider = SimpleNamespace(read=lambda: "synthetic-device")
    storage._index_path = index
    storage.set_secret("fixture", "synthetic-value")
    return storage, backend


@pytest.mark.parametrize("custody", [False, True])
def test_rotation_refuses_before_accessing_index_or_backend(custody: bool) -> None:
    # Missing backend/index fields make any attempted access fail this test.
    storage = object.__new__(KeyringSecretStorage)
    storage._custody_hwid = custody
    with pytest.raises(SecretStorageError, match="reviewed controlled ceremony"):
        storage.rotate_master_key()


def test_rotation_refusal_preserves_readable_records_when_backend_would_fail(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.json"
    storage, backend = _synthetic_storage(index)
    before_records = dict(backend.records)
    before_index = index.read_bytes()
    before_calls = backend.calls
    backend.fail_secret_write = True

    with pytest.raises(SecretStorageError):
        storage.rotate_master_key()

    assert backend.records == before_records
    assert index.read_bytes() == before_index
    assert backend.calls == before_calls
    assert storage.get_secret("fixture") == "synthetic-value"


@pytest.mark.parametrize("index_state", ["missing", "corrupt", "incomplete"])
def test_rotation_refusal_does_not_trust_incomplete_inventory(
    tmp_path: Path, index_state: str
) -> None:
    index = tmp_path / "index.json"
    storage, backend = _synthetic_storage(index)
    if index_state == "missing":
        index.unlink()
    elif index_state == "corrupt":
        index.write_bytes(b"not-json")
    else:
        index.write_text('{"version":1,"keys":{}}', encoding="utf-8")
    before_index = index.read_bytes() if index.exists() else None
    before_records = dict(backend.records)
    before_calls = backend.calls

    with pytest.raises(SecretStorageError, match="reviewed controlled ceremony"):
        storage.rotate_master_key()

    assert backend.records == before_records
    assert backend.calls == before_calls
    assert (index.read_bytes() if index.exists() else None) == before_index
    assert storage.get_secret("fixture") == "synthetic-value"
