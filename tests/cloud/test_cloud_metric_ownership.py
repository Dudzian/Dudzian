from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from bot_core.cloud import service as cloud_service
from bot_core.cloud.config import CloudServerConfig
from bot_core.cloud.orchestrator import CloudOrchestrator
from bot_core.observability.metrics import GaugeMetric, MetricsRegistry


def test_cloud_current_owner_publishes_stopped_health(monkeypatch):
    registry = MetricsRegistry()
    context = SimpleNamespace(metrics_registry=registry, start=Mock(), close=Mock())
    transport = SimpleNamespace(address="inert:current", start=Mock(), stop=Mock())
    monkeypatch.setattr(cloud_service, "LocalRuntimeServer", lambda *args, **kwargs: transport)
    runtime = cloud_service.CloudRuntimeService(
        CloudServerConfig(), context_builder=lambda **kwargs: context
    )

    runtime.start()
    health = registry.get("bot_cloud_health_status")
    assert isinstance(health, GaugeMetric)
    try:
        assert health.value() == 1
    finally:
        runtime.stop()
    assert health.value() == 0
    transport.stop.assert_called_once()
    context.close.assert_called_once()


def test_cloud_metric_write_and_generation_handoff_share_a_boundary(monkeypatch):
    registry = MetricsRegistry()
    old_context = SimpleNamespace(metrics_registry=registry, start=Mock(), close=Mock())
    new_context = SimpleNamespace(metrics_registry=registry, start=Mock(), close=Mock())
    contexts = iter((old_context, new_context))
    replacement_built = Event()
    stop_publication = Event()
    release_publication = Event()
    stopping_armed = Event()
    starting_replacement = Event()
    publication_owns_lock = []
    sync_metrics = CloudOrchestrator._sync_metrics

    def build_context(**kwargs):
        context = next(contexts)
        if context is new_context:
            replacement_built.set()
        return context

    def pause_old_stop(orchestrator, snapshot):
        if (
            orchestrator._context is old_context
            and snapshot["status"] == "stopped"
            and stopping_armed.is_set()
        ):
            publication_owns_lock.append(runtime._lock.locked())
            stop_publication.set()
            assert release_publication.wait(5)
        sync_metrics(orchestrator, snapshot)

    monkeypatch.setattr(CloudOrchestrator, "_sync_metrics", pause_old_stop)
    monkeypatch.setattr(
        cloud_service,
        "LocalRuntimeServer",
        lambda *args, **kwargs: SimpleNamespace(address="inert:test", start=Mock(), stop=Mock()),
    )
    runtime = cloud_service.CloudRuntimeService(CloudServerConfig(), context_builder=build_context)
    runtime.start()
    health = registry.get("bot_cloud_health_status")
    worker_errors = registry.get("bot_cloud_worker_last_error")
    overall_error = registry.get("bot_cloud_last_error")
    assert isinstance(health, GaugeMetric)
    assert isinstance(worker_errors, GaugeMetric)
    assert isinstance(overall_error, GaugeMetric)

    def start_replacement():
        starting_replacement.set()
        runtime.start()

    try:
        previous = old_context.cloud_orchestrator
        previous._set_health(
            workers={
                "retrain": {"lastError": "scheduler_failure"},
                "marketplace": {"lastError": "refresh_failed"},
            }
        )
        scheduler = {"worker": "retrain", "error": "scheduler_failure"}
        marketplace = {"worker": "marketplace", "error": "refresh_failed"}
        assert worker_errors.value(labels=scheduler) == 1
        assert worker_errors.value(labels=marketplace) == 1
        assert overall_error.value(labels={"error": "scheduler_failure"}) == 1

        stopping_armed.set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            stopping = pool.submit(runtime.stop)
            try:
                assert stop_publication.wait(5)
                restart = pool.submit(start_replacement)
                assert starting_replacement.wait(5)
                assert publication_owns_lock == [True]
                assert not replacement_built.is_set()
            finally:
                release_publication.set()
            stopping.result(5)
            restart.result(5)
        assert runtime.context is new_context
        assert health.value() == 1
        assert worker_errors.value(labels=scheduler) == 0
        assert worker_errors.value(labels=marketplace) == 0
        assert overall_error.value(labels={"error": "scheduler_failure"}) == 0
        assert "refresh_failed" not in registry.render_prometheus()
        assert "scheduler_failure" not in registry.render_prometheus()

        active = new_context.cloud_orchestrator
        active._set_health(workers={"marketplace": {"lastError": "refresh_failed"}})
        assert health.value() == 0
        assert worker_errors.value(labels=marketplace) == 1
        assert overall_error.value(labels={"error": "refresh_failed"}) == 1
        active._set_health(workers={"marketplace": {"lastError": None}})
        assert health.value() == 1
        assert worker_errors.value(labels=marketplace) == 0
        assert overall_error.value(labels={"error": "refresh_failed"}) == 0
        old_context.close.assert_called_once()
        new_context.close.assert_not_called()
    finally:
        runtime.close()
    assert health.value() == 0
    new_context.close.assert_called_once()
