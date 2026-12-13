import base64
import json
from datetime import date
from multiprocessing import get_context
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nacl.signing import SigningKey

from bot_core.security import fingerprint, ui_bridge
from bot_core.security.license_service import (
    LicenseRollbackDetectedError,
    LicenseService,
    LicenseStateTamperedError,
)
from tests.test_security_license import StaticHwIdProvider, _sample_payload, _write_license_bundle


def service_for(root, verify_key, day):
    return LicenseService(
        verify_key_hex=verify_key,
        hwid_provider=StaticHwIdProvider("TEST-HWID-001"),
        today_provider=lambda: day,
        status_path=root / "status.json",
        state_path=root / "clock.json",
        audit_log_path=root / "audit.log",
        binding_secret_path=root / "binding.key",
    )


def isolate_signing_store():
    fingerprint.get_local_fingerprint = lambda: "isolated-test-host"
    fingerprint._load_secret_from_keyring = lambda: None
    fingerprint._store_secret_in_keyring = lambda _: False


def interrupted_after_commit(root, verify_key):
    isolate_signing_store()
    service = service_for(root, verify_key, date(2025, 7, 4))
    service._store_effective_date = lambda *args: os._exit(71)
    service.load_from_file(root / "test.lic")


def test_signed_status_survives_process_exit_before_views_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "isolated-test-host")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", lambda _: False)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    service = service_for(tmp_path, verify_key, date(2025, 7, 3))
    service.load_from_file(bundle)
    old_clock = (tmp_path / "clock.json").read_bytes()
    old_audit = (tmp_path / "audit.log").read_bytes()
    child = get_context("spawn").Process(
        target=interrupted_after_commit, args=(tmp_path, verify_key)
    )
    child.start()
    child.join(12)
    if child.is_alive():
        child.kill()
        child.join(5)
    assert child.exitcode == 71
    diagnostic = service.load_from_file(bundle, persist=False)
    assert diagnostic.effective_date == date(2025, 7, 4)
    assert (tmp_path / "clock.json").read_bytes() == old_clock
    assert (tmp_path / "audit.log").read_bytes() == old_audit


def test_qt_summary_keeps_signed_status_and_auxiliary_views_unmodified(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "isolated-test-host")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", lambda _: False)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    service_for(tmp_path, verify_key, date(2025, 7, 3)).load_from_file(bundle)
    history = [tmp_path / name for name in ("status.json", "clock.json", "audit.log")]
    before = [item.read_bytes() for item in history]
    monkeypatch.setattr(
        ui_bridge, "LicenseService", lambda: service_for(tmp_path, verify_key, date(2025, 7, 4))
    )
    summary = ui_bridge._read_license_summary(bundle)
    assert summary["effective_date"] == "2025-07-04"
    assert [item.read_bytes() for item in history] == before


def test_status_remains_authoritative_on_auxiliary_io_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "isolated-test-host")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", lambda _: False)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    service = service_for(tmp_path, verify_key, date(2025, 7, 4))

    def view_failed(*args):
        raise OSError("inert auxiliary I/O failure")

    monkeypatch.setattr(service, "_store_effective_date", view_failed)
    monkeypatch.setattr(service, "_append_audit_log", view_failed)
    assert service.load_from_file(bundle).effective_date == date(2025, 7, 4)
    reader = service_for(tmp_path, verify_key, date(2025, 7, 3))
    assert reader.load_from_file(bundle, persist=False).effective_date == date(2025, 7, 4)


def write_identity(root, key, identity, hwid, sequence=1):
    payload = _sample_payload(sequence, "2025-07-01")
    payload["license_id"] = identity
    payload["hwid"] = hwid
    bundle = root / (identity + ".lic")
    _write_license_bundle(bundle, payload, key)
    return bundle


def isolate(monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "isolated-test-host")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", lambda _: False)


def test_distinct_valid_identities_keep_independent_committed_dates(tmp_path, monkeypatch):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    a = write_identity(tmp_path, key, "qa-a", "QA-A")
    b = write_identity(tmp_path, key, "qa-b", "QA-B")
    service_for(tmp_path, verify_key, date(2025, 7, 8)).load_from_file(a, expected_hwid="QA-A")
    service_for(tmp_path, verify_key, date(2025, 7, 6)).load_from_file(b, expected_hwid="QA-B")
    reader = service_for(tmp_path, verify_key, date(2025, 7, 3))
    assert reader.load_from_file(a, expected_hwid="QA-A").effective_date == date(2025, 7, 8)
    assert reader.load_from_file(b, expected_hwid="QA-B").effective_date == date(2025, 7, 6)


def test_absent_status_authentication_refuses_initial_commit(tmp_path, monkeypatch):
    from bot_core.security.hwid import HwIdProviderError
    from bot_core.security.license_service import LicenseServiceError

    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    payload = _sample_payload(1, "2025-07-01")
    del payload["hwid"]
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, payload, key)
    service = service_for(tmp_path, verify_key, date(2025, 7, 4))

    def unavailable():
        raise HwIdProviderError("inert unavailable fingerprint")

    def no_secret(**kwargs):
        raise fingerprint.FingerprintError("inert unavailable storage")

    monkeypatch.setattr(service._hwid_provider, "read", unavailable)
    monkeypatch.setattr(
        "bot_core.security.license_service.sign_license_payload", lambda *a, **k: no_secret()
    )
    with pytest.raises(LicenseServiceError):
        service.load_from_file(bundle)
    assert not (tmp_path / "status.json").exists()


def test_invalid_audit_encoding_does_not_change_commit_decision(tmp_path, monkeypatch, caplog):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = write_identity(tmp_path, key, "qa-a", "TEST-HWID-001")
    audit = tmp_path / "audit.log"
    audit.write_bytes(b"\xff\n")
    service = service_for(tmp_path, verify_key, date(2025, 7, 4))
    assert service.load_from_file(bundle).effective_date == date(2025, 7, 4)
    assert "logu audytowego" in caplog.text
    assert service.load_from_file(bundle, persist=False).effective_date == date(2025, 7, 4)


def test_history_alias_resolves_to_one_status_file(tmp_path, monkeypatch):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = write_identity(tmp_path, key, "qa-a", "TEST-HWID-001")
    original = service_for(tmp_path, verify_key, date(2025, 7, 4))
    original.load_from_file(bundle)
    alias = tmp_path / "alias.json"
    alias.symlink_to(tmp_path / "status.json")
    reader = service_for(tmp_path, verify_key, date(2025, 7, 5))
    reader._status_path = alias
    reader.load_from_file(bundle)
    assert alias.is_symlink()
    assert original.load_from_file(bundle, persist=False).effective_date == date(2025, 7, 5)


def test_qt_keeps_terminal_history_failure(tmp_path, monkeypatch):
    from bot_core.security.license_service import LicenseStateTamperedError

    key = SigningKey.generate()
    bundle = write_identity(tmp_path, key, "qa-a", "TEST-HWID-001")
    service = service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 4))

    def invalid_history(*args, **kwargs):
        raise LicenseStateTamperedError("inert terminal history failure")

    monkeypatch.setattr(service, "load_from_file", invalid_history)
    monkeypatch.setattr(ui_bridge, "LicenseService", lambda: service)
    monkeypatch.setattr(
        ui_bridge, "validate_license", lambda **kwargs: pytest.fail("legacy validator selected")
    )
    summary = ui_bridge._read_license_summary(bundle)
    assert summary["status"] == "invalid"
    assert summary["errors"] == ["inert terminal history failure"]


def test_license_identity_constraint_precedes_commit(tmp_path, monkeypatch):
    from bot_core.security.license_service import LicenseBundleError

    isolate(monkeypatch)
    key = SigningKey.generate()
    bundle = write_identity(tmp_path, key, "qa-a", "TEST-HWID-001")
    service = service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 4))
    with pytest.raises(LicenseBundleError):
        service.load_from_file(bundle, expected_license_id="qa-b")
    assert not (tmp_path / "status.json").exists()


def concurrent_writer(root, verify_key, identity, hwid, day, begin):
    isolate_signing_store()
    assert begin.wait(10)
    service_for(root, verify_key, date(2025, 7, day)).load_from_file(
        root / (identity + ".lic"),
        expected_hwid=hwid,
    )


def test_independent_processes_keep_both_identity_records(tmp_path, monkeypatch):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    a = write_identity(tmp_path, key, "qa-a", "QA-A")
    b = write_identity(tmp_path, key, "qa-b", "QA-B")
    ctx = get_context("spawn")
    begin = ctx.Event()
    workers = [
        ctx.Process(
            target=concurrent_writer, args=(tmp_path, verify_key, identity, hwid, day, begin)
        )
        for identity, hwid, day in [("qa-a", "QA-A", 8), ("qa-b", "QA-B", 6)]
    ]
    for worker in workers:
        worker.start()
    try:
        begin.set()
        for worker in workers:
            worker.join(12)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(5)
    reader = service_for(tmp_path, verify_key, date(2025, 7, 3))
    assert reader.load_from_file(a, expected_hwid="QA-A", persist=False).effective_date == date(
        2025, 7, 8
    )
    assert reader.load_from_file(b, expected_hwid="QA-B", persist=False).effective_date == date(
        2025, 7, 6
    )


def interrupted_before_commit(root, verify_key):
    from pathlib import Path

    isolate_signing_store()
    service = service_for(root, verify_key, date(2025, 7, 4))
    original_replace = Path.replace

    def stop_at_commit(path, target):
        if target == root / "status.json":
            os._exit(72)
        return original_replace(path, target)

    Path.replace = stop_at_commit
    service.load_from_file(root / "test.lic")


def test_exit_before_atomic_replace_preserves_history(tmp_path, monkeypatch):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    service = service_for(tmp_path, verify_key, date(2025, 7, 3))
    service.load_from_file(bundle)
    files = [tmp_path / name for name in ("status.json", "clock.json", "audit.log")]
    before = [path.read_bytes() for path in files]
    child = get_context("spawn").Process(
        target=interrupted_before_commit, args=(tmp_path, verify_key)
    )
    child.start()
    child.join(12)
    if child.is_alive():
        child.kill()
        child.join(5)
    assert child.exitcode == 72
    assert [path.read_bytes() for path in files] == before
    assert service.load_from_file(bundle).effective_date == date(2025, 7, 3)


def test_remote_record_does_not_replace_local_identity_projection(tmp_path, monkeypatch):
    import json

    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    local = write_identity(tmp_path, key, "local", "TEST-HWID-001")
    remote = write_identity(tmp_path, key, "remote", "QA-B")
    service = service_for(tmp_path, verify_key, date(2025, 7, 4))
    service.load_from_file(local)
    service.load_from_file(
        remote,
        expected_hwid="QA-B",
        expected_license_id="remote",
        publish_local_status=False,
    )
    doc = json.loads((tmp_path / "status.json").read_bytes())
    assert doc["license_id"] == "local"
    assert doc["local_hwid"] == "TEST-HWID-001"
    assert {record["license_id"] for record in doc["history"].values()} == {"local", "remote"}


def test_same_license_id_with_two_signed_hwid_bindings_is_independent(tmp_path, monkeypatch):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    first = write_identity(tmp_path, key, "qa-shared", "QA-A", sequence=8)
    first = first.rename(tmp_path / "first.lic")
    second = write_identity(tmp_path, key, "qa-shared", "QA-B", sequence=2)
    service_for(tmp_path, verify_key, date(2025, 7, 8)).load_from_file(first, expected_hwid="QA-A")
    assert service_for(tmp_path, verify_key, date(2025, 7, 6)).load_from_file(
        second, expected_hwid="QA-B"
    ).effective_date == date(2025, 7, 6)
    reader = service_for(tmp_path, verify_key, date(2025, 7, 3))
    assert reader.load_from_file(first, expected_hwid="QA-A", persist=False).effective_date == date(
        2025, 7, 8
    )


def read_sparse_history_in_child(root, verify_key, result):
    isolate_signing_store()
    reader = service_for(root, verify_key, date(2025, 7, 3))
    snapshot = reader.load_from_file(root / "sparse.lic", persist=False)
    records, document = reader._read_verified_history(
        root / "status.json", legacy_fingerprints=("TEST-HWID-001", "TEST-HWID-001")
    )
    bound = next(iter(records.values()))
    result.put(
        (
            snapshot.effective_date,
            bound.sequence,
            bound.issued_at.date(),
            "sequence" in document["monotonic"],
            "issued_at" in document["monotonic"],
        )
    )


def test_sparse_license_keeps_authenticated_bounds_after_process_restart(tmp_path, monkeypatch):
    import json

    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    writer = service_for(tmp_path, verify_key, date(2025, 7, 8))
    active = write_identity(tmp_path, key, "persistent", "TEST-HWID-001", sequence=8)
    writer.load_from_file(active)

    # Reconstruct the original signed v2 layout, where each historical record
    # also held the last accepted metadata. Migrate it on the next commit.
    status = tmp_path / "status.json"
    document = json.loads(status.read_bytes())
    document.pop("signature")
    document.pop("history_layout")
    identity = next(iter(document["history"]))
    document["history"][identity] = document["monotonic"]
    document["signature"] = fingerprint.sign_license_payload(
        document, fingerprint="license-history-v2", secret_path=tmp_path / "binding.key"
    )
    status.write_text(json.dumps(document), encoding="utf-8")

    sparse = _sample_payload(9, "2025-07-02")
    sparse["license_id"] = "persistent"
    del sparse["issued_at"]
    del sparse["sequence"]
    bundle = tmp_path / "sparse.lic"
    _write_license_bundle(bundle, sparse, key)
    writer.load_from_file(bundle)
    before = status.read_bytes()

    spawn = get_context("spawn")
    result = spawn.Queue()
    child = spawn.Process(target=read_sparse_history_in_child, args=(tmp_path, verify_key, result))
    child.start()
    try:
        assert result.get(timeout=15) == (date(2025, 7, 8), 8, date(2025, 7, 1), False, False)
    finally:
        child.join(5)
        if child.is_alive():
            child.kill()
            child.join(5)
        result.close()
        result.join_thread()
    assert child.exitcode == 0
    assert status.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "issued_at", "expected"),
    [
        ("issued_at", "2025-01-15", "2025-01-15T00:00:00Z"),
        ("issued_at", "2025-07-01", "2025-07-01T00:00:00Z"),
        ("issued_at", "2025-07-01T16:30:45", "2025-07-01T16:30:45Z"),
        ("issued_at", "2025-07-01T16:30:45Z", "2025-07-01T16:30:45Z"),
        ("issued_at", "2025-07-01T16:30:45+00:00", "2025-07-01T16:30:45Z"),
        ("issued_at", "2025-07-01T00:30:00+02:00", "2025-06-30T22:30:00Z"),
        ("issued_at", "2025-01-15T23:30:00-03:00", "2025-01-16T02:30:00Z"),
        ("issuedAt", "2025-07-01T00:30:00+02:00", "2025-06-30T22:30:00Z"),
    ],
)
def test_signed_issuance_time_is_stored_in_utc(tmp_path, monkeypatch, field, issued_at, expected):
    isolate(monkeypatch)
    key = SigningKey.generate()
    payload = _sample_payload(8, issued_at)
    payload.pop("issued_at")
    payload[field] = issued_at
    bundle = tmp_path / "test.lic"
    _write_license_bundle(bundle, payload, key)
    original = bundle.read_bytes()
    service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 8)).load_from_file(bundle)

    document = json.loads((tmp_path / "status.json").read_bytes())
    assert document["monotonic"]["issued_at"] == expected
    assert next(iter(document["history"].values()))["issued_at"] == expected
    assert bundle.read_bytes() == original


def migrate_sparse_license_in_child(root, verify_key):
    isolate_signing_store()
    service_for(root, verify_key, date(2025, 7, 8)).load_from_file(root / "sparse.lic")


def check_migrated_history_in_child(root, verify_key):
    isolate_signing_store()
    reader = service_for(root, verify_key, date(2025, 7, 3))
    snapshot = reader.load_from_file(root / "sparse.lic", persist=False)
    assert snapshot.effective_date == date(2025, 7, 8)
    with pytest.raises(LicenseRollbackDetectedError):
        reader.load_from_file(root / "older.lic", persist=False)


def run_history_process(monkeypatch, zone, target, root, verify_key):
    with monkeypatch.context() as environment:
        environment.setenv("TZ", zone)
        child = get_context("spawn").Process(target=target, args=(root, verify_key))
        child.start()
    child.join(15)
    if child.is_alive():
        child.kill()
        child.join(5)
        pytest.fail(f"{target.__name__} did not finish in {zone}")
    assert child.exitcode == 0


@pytest.mark.parametrize(
    ("writer_zone", "reader_zone", "legacy_issued_at", "expected", "older_issued_at"),
    [
        ("UTC", "Europe/Warsaw", "2025-07-01", "2025-07-01T00:00:00Z", "2025-06-30T23:59:59Z"),
        (
            "Europe/Warsaw",
            "UTC",
            "2025-01-15T17:30:00",
            "2025-01-15T17:30:00Z",
            "2025-01-15T17:29:59Z",
        ),
        (
            "Europe/Warsaw",
            "UTC",
            "2025-06-30T22:00:00Z",
            "2025-06-30T22:00:00Z",
            "2025-06-30T21:59:59Z",
        ),
    ],
)
def test_signed_v2_history_migrates_across_time_zones(
    tmp_path, monkeypatch, writer_zone, reader_zone, legacy_issued_at, expected, older_issued_at
):
    isolate(monkeypatch)
    key = SigningKey.generate()
    verify_key = key.verify_key.encode().hex()
    active = write_identity(tmp_path, key, "persistent", "TEST-HWID-001", sequence=8)
    service_for(tmp_path, verify_key, date(2025, 7, 8)).load_from_file(active)

    status = tmp_path / "status.json"
    document = json.loads(status.read_bytes())
    document.pop("signature")
    document.pop("history_layout")
    identity = next(iter(document["history"]))
    document["monotonic"]["issued_at"] = legacy_issued_at
    document["history"][identity] = document["monotonic"]
    document["signature"] = fingerprint.sign_license_payload(
        document, fingerprint="license-history-v2", secret_path=tmp_path / "binding.key"
    )
    status.write_text(json.dumps(document), encoding="utf-8")

    older = _sample_payload(8, older_issued_at)
    older["license_id"] = "persistent"
    _write_license_bundle(tmp_path / "older.lic", older, key)
    sparse = dict(older)
    del sparse["issued_at"]
    del sparse["sequence"]
    _write_license_bundle(tmp_path / "sparse.lic", sparse, key)

    run_history_process(
        monkeypatch, writer_zone, migrate_sparse_license_in_child, tmp_path, verify_key
    )
    migrated = json.loads(status.read_bytes())
    assert migrated["history_layout"] == "bounds"
    assert migrated["history"][identity]["sequence"] == 8
    assert migrated["history"][identity]["issued_at"] == expected

    paths = [tmp_path / name for name in ("status.json", "clock.json", "audit.log")]
    before = [path.read_bytes() for path in paths]
    run_history_process(
        monkeypatch, reader_zone, check_migrated_history_in_child, tmp_path, verify_key
    )
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize(
    ("disk", "ring", "accepted"),
    [
        ("valid", "missing", True),
        ("missing", "valid", True),
        ("valid", "valid", True),
        ("different", "valid", True),
        ("valid", "different", False),
        ("missing", "missing", False),
        ("empty", "missing", False),
        ("valid", "unavailable", True),
        ("missing", "unavailable", False),
        ("valid", "invalid", False),
    ],
)
def test_license_diagnostics_do_not_modify_secret_stores(
    tmp_path, monkeypatch, disk, ring, accepted
):
    secret = bytes(range(48))
    other_secret = bytes(reversed(secret))
    backend = SimpleNamespace(
        get_password=Mock(return_value=base64.b64encode(secret).decode("ascii")),
        set_password=Mock(),
        delete_password=Mock(),
    )
    monkeypatch.setitem(sys.modules, "keyring", backend)
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "synthetic-diagnostic-host")
    key = SigningKey.generate()
    service = service_for(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 4))
    bundle = tmp_path / "diagnostic.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    expected = service.load_from_file(bundle).payload_sha256

    binding = tmp_path / "binding.key"
    if disk == "missing":
        binding.unlink()
    elif disk == "empty":
        binding.write_bytes(b"")
    elif disk == "different":
        fingerprint._write_encrypted_secret(other_secret, binding)
    if ring == "missing":
        backend.get_password.return_value = None
    elif ring == "different":
        backend.get_password.return_value = base64.b64encode(other_secret).decode("ascii")
    elif ring == "unavailable":
        backend.get_password.side_effect = OSError("synthetic keyring unavailable")
    elif ring == "invalid":
        backend.get_password.return_value = '{"secret_b64": ""}'

    backend.get_password.reset_mock()
    backend.set_password.reset_mock()

    def read_existing_record(service, username):
        try:
            return backend.get_password(service, username)
        except OSError:
            return None

    monkeypatch.setattr(fingerprint, "read_existing_password", read_existing_record)
    disk_writer = Mock(wraps=fingerprint._write_encrypted_secret)
    random_bytes = Mock(wraps=fingerprint.os.urandom)
    monkeypatch.setattr(fingerprint, "_write_encrypted_secret", disk_writer)
    monkeypatch.setattr(fingerprint.os, "urandom", random_bytes)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    if accepted:
        assert service.load_from_file(bundle, persist=False).payload_sha256 == expected
    else:
        with pytest.raises(LicenseStateTamperedError):
            service.load_from_file(bundle, persist=False)

    backend.get_password.assert_called_once()
    backend.set_password.assert_not_called()
    backend.delete_password.assert_not_called()
    disk_writer.assert_not_called()
    random_bytes.assert_not_called()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_load_existing_secret_without_creation_preserves_keyring_sync(monkeypatch, tmp_path):
    secret = bytes(range(48))
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: secret)
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "SYNTHETIC-KEYRING-DEVICE")
    path = tmp_path / "binding.key"

    assert fingerprint.load_license_secret(path, create=False) == secret
    assert path.is_file()
    assert fingerprint._load_secret_from_disk(path) == (secret, "encrypted")
