from concurrent.futures import ThreadPoolExecutor
from datetime import date
from multiprocessing import get_context
from threading import Event
from unittest.mock import Mock

import pytest
import yaml
from nacl.signing import SigningKey

from bot_core.cloud.config import CloudServerConfig
from bot_core.cloud.service import CloudRuntimeService
from bot_core.config.loader import load_core_config
from bot_core.runtime.pipeline import MultiStrategyRuntime
from bot_core.security import fingerprint
from bot_core.security.license_service import LicenseBundleError, LicenseService
from tests.cloud.test_cloud_service_health import _FakeServer
from tests.test_security_license import StaticHwIdProvider, _sample_payload, _write_license_bundle


@pytest.mark.parametrize("section", [None, False, True, [], [{"enabled": True}], "tls", 0])
def test_metrics_loader_rejects_nonmapping_tls(tmp_path, section):
    path = tmp_path / "core.yaml"
    path.write_text(yaml.safe_dump({"runtime": {"metrics_service": {"tls": section}}}))
    with pytest.raises(ValueError):
        load_core_config(path)


def test_cloud_failed_context_start_never_constructs_transport(monkeypatch):
    attempts = []
    phases = []
    factory = Mock(return_value=Mock())
    monkeypatch.setattr("bot_core.cloud.service.LocalRuntimeServer", factory)

    def builder(**_):
        context = Mock()
        context.start.side_effect = RuntimeError("synthetic start failure")
        attempts.append(context)
        return context

    service = CloudRuntimeService(
        CloudServerConfig(), context_builder=builder, ready_hook=phases.append
    )
    try:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="synthetic start failure"):
                service.start()
            assert service.address is None
            assert service.health_snapshot["status"] == "degraded"
        assert len(attempts) == 2
        for context in attempts:
            context.close.assert_called_once()
        factory.assert_not_called()
        assert phases == []
    finally:
        service.stop()


def test_canceled_cloud_attempt_keeps_cleanup_until_context_start_returns(monkeypatch):
    started, resume = Event(), Event()
    context = Mock()

    def start_context():
        started.set()
        assert resume.wait(5)

    context.start.side_effect = start_context
    factory = Mock(side_effect=_FakeServer)
    monkeypatch.setattr("bot_core.cloud.service.LocalRuntimeServer", factory)
    service = CloudRuntimeService(CloudServerConfig(), context_builder=lambda **_: context)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(service.start)
        try:
            assert started.wait(5)
            service.stop()
            context.close.assert_not_called()
            assert service.health_snapshot["status"] == "stopped"
        finally:
            resume.set()
        pending.result(timeout=5)
    context.close.assert_called_once()
    factory.assert_not_called()


@pytest.mark.parametrize("async_shutdown", [False, True])
def test_pipeline_closes_bootstrap_after_stream_stop_error(async_shutdown):
    import asyncio

    bootstrap = Mock()
    stream = Mock()
    stream.stop.side_effect = RuntimeError("synthetic stream shutdown failure")

    async def stop_async():
        stream.stop()

    stream.stop_async = stop_async
    runtime = MultiStrategyRuntime(
        bootstrap=bootstrap,
        scheduler=Mock(),
        data_feed=Mock(),
        signal_sink=Mock(),
        strategies={},
        schedules=(),
        capital_policy=Mock(),
        stream_feed=stream,
        optimization_scheduler=Mock(),
        optimization_queue=Mock(),
    )
    with pytest.raises(RuntimeError, match="synthetic stream shutdown failure"):
        if async_shutdown:
            asyncio.run(runtime.shutdown_async())
        else:
            runtime.shutdown()
    runtime.optimization_scheduler.stop.assert_called_once()
    runtime.optimization_queue.shutdown.assert_called_once()
    bootstrap.close.assert_called_once()


def _service(root, key, current_date):
    return LicenseService(
        verify_key_hex=key,
        hwid_provider=StaticHwIdProvider("TEST-HWID-001"),
        today_provider=lambda: current_date,
        state_path=root / "clock.json",
        status_path=root / "status.json",
        audit_log_path=root / "audit.log",
        binding_secret_path=root / "binding.key",
    )


def _isolate_fingerprint(monkeypatch):
    monkeypatch.setattr(fingerprint, "get_local_fingerprint", lambda: "test-process-host")
    monkeypatch.setattr(fingerprint, "_load_secret_from_keyring", lambda: None)
    monkeypatch.setattr(fingerprint, "_store_secret_in_keyring", lambda _: False)


def _write_worker(root, key, entered, release):
    service = _service(root, key, date(2025, 7, 3))
    write = service._write_status_snapshot

    def controlled_write(snapshot, **kwargs):
        entered.set()
        assert release.wait(10)
        write(snapshot, **kwargs)

    service._write_status_snapshot = controlled_write
    with pytest.MonkeyPatch.context() as monkeypatch:
        _isolate_fingerprint(monkeypatch)
        service.load_from_file(root / "synthetic.lic")


def _read_and_commit_worker(root, key, entered):
    service = _service(root, key, date(2025, 7, 4))
    entered.set()
    with pytest.MonkeyPatch.context() as monkeypatch:
        _isolate_fingerprint(monkeypatch)
        service.load_from_file(root / "synthetic.lic")


def test_license_writer_holds_process_lock_through_commit(tmp_path, monkeypatch):
    _isolate_fingerprint(monkeypatch)
    fcntl = pytest.importorskip("fcntl")
    signing_key = SigningKey.generate()
    _write_license_bundle(tmp_path / "synthetic.lic", _sample_payload(1, "2025-07-01"), signing_key)
    key = signing_key.verify_key.encode().hex()
    process_context = get_context("spawn")
    entered, release, contender_entered = (process_context.Event() for _ in range(3))
    worker = process_context.Process(target=_write_worker, args=(tmp_path, key, entered, release))
    contender = process_context.Process(
        target=_read_and_commit_worker, args=(tmp_path, key, contender_entered)
    )
    worker.start()
    try:
        assert entered.wait(10)
        contender.start()
        assert contender_entered.wait(10)
        with (tmp_path / "status.json.lock").open("rb") as handle:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        release.set()
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        if contender.pid is not None:
            contender.join(10)
            if contender.is_alive():
                contender.terminate()
                contender.join()
    assert worker.exitcode == 0
    assert contender.exitcode == 0
    assert _service(tmp_path, key, date(2025, 7, 2)).load_from_file(
        tmp_path / "synthetic.lic"
    ).effective_date == date(2025, 7, 4)


def test_signed_state_provides_floor_if_legacy_clock_view_lags(tmp_path):
    key = SigningKey.generate()
    bundle = tmp_path / "synthetic.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    public = key.verify_key.encode().hex()
    _service(tmp_path, public, date(2025, 7, 10)).load_from_file(bundle)
    (tmp_path / "clock.json").unlink()
    snapshot = _service(tmp_path, public, date(2025, 7, 5)).load_from_file(bundle)
    assert snapshot.effective_date == date(2025, 7, 10)


def test_expired_trial_refused_before_initial_commit(tmp_path):
    key = SigningKey.generate()
    bundle = tmp_path / "synthetic.lic"
    payload = _sample_payload(1, "2025-07-01")
    payload["trial"] = {"enabled": True, "expires_at": "2025-07-01"}
    _write_license_bundle(bundle, payload, key)
    service = _service(tmp_path, key.verify_key.encode().hex(), date(2025, 7, 5))
    with pytest.raises(LicenseBundleError, match="trial"):
        service.load_from_file(bundle)
    diagnostic = service.load_from_file(bundle, persist=False)
    assert not diagnostic.capabilities.is_trial_active()
    assert not (tmp_path / "status.json").exists()
    assert not (tmp_path / "clock.json").exists()
    assert not (tmp_path / "audit.log").exists()


def test_interrupted_status_replace_preserves_all_history_views(tmp_path, monkeypatch):
    from pathlib import Path

    key = SigningKey.generate()
    bundle = tmp_path / "synthetic.lic"
    _write_license_bundle(bundle, _sample_payload(1, "2025-07-01"), key)
    public = key.verify_key.encode().hex()
    _service(tmp_path, public, date(2025, 7, 3)).load_from_file(bundle)
    history = [tmp_path / name for name in ("clock.json", "status.json", "audit.log")]
    before = [path.read_bytes() for path in history]
    actual_replace = Path.replace

    def interrupt_status(path, destination):
        if destination == tmp_path / "status.json":
            raise OSError("synthetic interruption before commit")
        return actual_replace(path, destination)

    monkeypatch.setattr(Path, "replace", interrupt_status)
    with pytest.raises(OSError, match="before commit"):
        _service(tmp_path, public, date(2025, 7, 4)).load_from_file(bundle)
    assert [path.read_bytes() for path in history] == before
