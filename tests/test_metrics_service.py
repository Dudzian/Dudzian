"""Testy serwera MetricsService obsługującego telemetrię UI."""

from __future__ import annotations

import json
import hashlib
import time
from contextlib import contextmanager
from threading import Event

import pytest

grpc = pytest.importorskip("grpc", reason="Wymaga biblioteki grpcio")
trading_pb2 = pytest.importorskip(
    "bot_core.generated.trading_pb2",
    reason="Brak wygenerowanych stubów trading_pb2",
)
trading_pb2_grpc = pytest.importorskip(
    "bot_core.generated.trading_pb2_grpc",
    reason="Brak wygenerowanych stubów trading_pb2_grpc",
)

pytestmark = pytest.mark.requires_trading_stubs

from bot_core.config.models import ServiceTokenConfig
from bot_core.security.tokens import build_service_token_validator
from bot_core.runtime.metrics_service import (
    MetricsServer,
    MetricsSnapshotStore,
    MetricsServiceServicer,
    ReduceMotionAlertSink,
    OverlayBudgetAlertSink,
    UiTelemetryAlertSink,
    create_server,
)
from bot_core.alerts import DefaultAlertRouter
from bot_core.alerts.audit import InMemoryAlertAuditLog
from bot_core.alerts.base import AlertRouter, AlertChannel, AlertMessage


@contextmanager
def _metrics_channel(server):
    server.start()
    try:
        channel = grpc.insecure_channel(server.address)
        try:
            yield channel
        finally:
            channel.close()
    finally:
        server.stop(grace=0)


@pytest.mark.parametrize("failure", ["create", "close"])
def test_metrics_channel_error_stops_server(monkeypatch, failure):
    from unittest.mock import Mock

    server = Mock()
    channel = Mock()
    if failure == "close":
        channel.close.side_effect = RuntimeError("close")
    factory = Mock(return_value=channel)
    if failure == "create":
        factory.side_effect = RuntimeError("create")
    monkeypatch.setattr(grpc, "insecure_channel", factory)
    with pytest.raises(RuntimeError, match=failure):
        with _metrics_channel(server):
            assert failure == "close"
    server.start.assert_called_once_with()
    server.stop.assert_called_once_with(grace=0)
    assert channel.close.call_count == int(failure == "close")


@pytest.mark.timeout(5)
def test_push_and_stream_metrics(tmp_path, monkeypatch):
    """Przesyłanie i strumieniowanie metryk trafia do store oraz sinków."""

    received_notes: list[str] = []

    class CaptureSink:
        def handle_snapshot(self, snapshot) -> None:
            copy = trading_pb2.MetricsSnapshot()
            copy.CopyFrom(snapshot)
            received_notes.append(copy.notes)

    server = MetricsServer(host="127.0.0.1", port=0, sinks=[CaptureSink()], history_size=8)
    subscribed = Event()
    register = server.store.register

    def observe_registration():
        queue = register()
        subscribed.set()
        return queue

    monkeypatch.setattr(server.store, "register", observe_registration)
    with _metrics_channel(server) as channel:
        stub = trading_pb2_grpc.MetricsServiceStub(channel)

        snapshot = trading_pb2.MetricsSnapshot()
        snapshot.notes = "reduce_motion:true"
        snapshot.fps = 58.5
        ack = stub.PushMetrics(snapshot)
        assert ack.accepted is True

        # Strumień najpierw powinien dostarczyć historię.
        stream = stub.StreamMetrics(trading_pb2.MetricsRequest(include_ui_metrics=True), timeout=4)
        first = next(stream)
        assert first.notes == "reduce_motion:true"

        # Receiving the history does not guarantee registration for live events.
        assert subscribed.wait(2)
        # Dodaj kolejny snapshot i upewnij się, że trafi do strumienia.
        snapshot2 = trading_pb2.MetricsSnapshot()
        snapshot2.notes = "overlay_budget"
        snapshot2.fps = 60.0
        stub.PushMetrics(snapshot2)

        second = next(stream)
        assert second.notes == "overlay_budget"

        # Sink powinien otrzymać oba wpisy.
        assert received_notes == ["reduce_motion:true", "overlay_budget"]


def test_store_enforces_history_limit():
    store = MetricsSnapshotStore(maxlen=2)

    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = "one"
    store.append(snapshot)

    snapshot2 = trading_pb2.MetricsSnapshot()
    snapshot2.notes = "two"
    store.append(snapshot2)

    snapshot3 = trading_pb2.MetricsSnapshot()
    snapshot3.notes = "three"
    store.append(snapshot3)

    history = [snap.notes for snap in store.snapshot_history()]
    assert history == ["two", "three"]


def test_build_metrics_server_from_config_disabled():
    from bot_core.runtime.metrics_service import build_metrics_server_from_config
    from bot_core.config.models import MetricsServiceConfig

    config = MetricsServiceConfig(enabled=False)
    assert build_metrics_server_from_config(config) is None


@pytest.mark.timeout(5)
def test_jsonl_sink_and_create_server(tmp_path):
    jsonl_file = tmp_path / "metrics.jsonl"
    server = create_server(
        host="127.0.0.1",
        port=0,
        history_size=4,
        enable_logging_sink=False,
        jsonl_path=jsonl_file,
    )
    server.start()
    channel = grpc.insecure_channel(server.address)
    stub = trading_pb2_grpc.MetricsServiceStub(channel)
    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = "jsonl-test"
    snapshot.fps = 59.3
    stub.PushMetrics(snapshot)
    time.sleep(0.1)
    server.stop(grace=0)

    assert jsonl_file.exists()
    lines = [line for line in jsonl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "Plik JSONL powinien zawierać co najmniej jeden wpis"
    last = json.loads(lines[-1])
    assert last["notes"] == "jsonl-test"
    assert last["fps"] == pytest.approx(59.3)


@pytest.mark.timeout(5)
def test_metrics_server_requires_auth_token():
    token = "secret-token"
    server = create_server(
        host="127.0.0.1",
        port=0,
        history_size=4,
        enable_logging_sink=False,
        auth_token=token,
    )
    server.start()
    try:
        channel = grpc.insecure_channel(server.address)
        stub = trading_pb2_grpc.MetricsServiceStub(channel)

        snapshot = trading_pb2.MetricsSnapshot()
        snapshot.notes = "auth-test"

        with pytest.raises(grpc.RpcError) as exc:
            stub.PushMetrics(snapshot)
        assert exc.value.code() == grpc.StatusCode.UNAUTHENTICATED

        metadata = (("authorization", f"Bearer {token}"),)
        ack = stub.PushMetrics(snapshot, metadata=metadata)
        assert ack.accepted is True

        stream = stub.StreamMetrics(
            trading_pb2.MetricsRequest(include_ui_metrics=True),
            metadata=metadata,
        )
        first = next(stream)
        assert first.notes == "auth-test"
    finally:
        server.stop(grace=0)


@pytest.mark.timeout(5)
def test_metrics_server_rbac_scopes():
    reader_plain = "reader-secret"
    reader_hash = hashlib.sha256(reader_plain.encode("utf-8")).hexdigest()
    token_configs = [
        ServiceTokenConfig(
            token_id="writer",
            token_value="writer-secret",
            scopes=("metrics.write",),
        ),
        ServiceTokenConfig(
            token_id="reader",
            token_hash=f"sha256:{reader_hash}",
            scopes=("metrics.read",),
        ),
    ]
    validator = build_service_token_validator(token_configs, default_scope="metrics.read")
    server = create_server(
        host="127.0.0.1",
        port=0,
        history_size=4,
        enable_logging_sink=False,
        token_validator=validator,
    )
    server.start()
    channel = grpc.insecure_channel(server.address)
    stub = trading_pb2_grpc.MetricsServiceStub(channel)
    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = "rbac"
    snapshot.fps = 61.0

    try:
        with pytest.raises(grpc.RpcError) as exc:
            stub.PushMetrics(snapshot)
        assert exc.value.code() == grpc.StatusCode.UNAUTHENTICATED

        reader_meta = (("authorization", f"Bearer {reader_plain}"),)
        with pytest.raises(grpc.RpcError) as exc:
            stub.PushMetrics(snapshot, metadata=reader_meta)
        assert exc.value.code() == grpc.StatusCode.UNAUTHENTICATED

        writer_meta = (("authorization", "Bearer writer-secret"),)
        ack = stub.PushMetrics(snapshot, metadata=writer_meta)
        assert ack.accepted is True

        with pytest.raises(grpc.RpcError) as exc:
            list(
                stub.StreamMetrics(
                    trading_pb2.MetricsRequest(include_ui_metrics=True),
                    metadata=writer_meta,
                )
            )
        assert exc.value.code() == grpc.StatusCode.UNAUTHENTICATED

        stream = stub.StreamMetrics(
            trading_pb2.MetricsRequest(include_ui_metrics=True),
            metadata=reader_meta,
        )
        first = next(stream)
        assert first.notes == "rbac"
    finally:
        server.stop(grace=0)


class _RecorderRouter(AlertRouter):
    def __init__(self) -> None:
        self.channels: list[AlertChannel] = []
        self.messages: list[AlertMessage] = []

    def register(self, channel):  # pragma: no cover - nie używamy w teście
        self.channels.append(channel)

    def dispatch(self, message: AlertMessage) -> None:
        self.messages.append(message)


class _CaptureChannel(AlertChannel):
    def __init__(self) -> None:
        self.name = "capture"
        self.messages: list[AlertMessage] = []

    def send(self, message: AlertMessage) -> None:
        self.messages.append(message)

    def health_check(self) -> dict[str, str]:
        return {"status": "ok"}


def test_reduce_motion_alert_sink_dispatches_alert():
    router = _RecorderRouter()
    sink = ReduceMotionAlertSink(
        router,
        category="ui.performance",
        severity_active="critical",
        severity_recovered="notice",
    )
    store = MetricsSnapshotStore(maxlen=8)
    servicer = MetricsServiceServicer(store, sinks=[sink])

    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = json.dumps(
        {
            "event": "reduce_motion",
            "active": True,
            "overlay_active": 2,
            "overlay_allowed": 3,
            "fps_target": 120,
            "window_count": 2,
            "disable_secondary_fps": 90,
            "tag": "ci-smoke",
        }
    )
    snapshot.fps = 47.2
    servicer.PushMetrics(snapshot, None)

    assert len(router.messages) == 1
    message = router.messages[0]
    assert message.category == "ui.performance"
    assert message.severity == "critical"
    assert "Reduce motion" in message.title
    assert message.context["event"] == "reduce_motion"
    assert message.context["active"] == "true"
    assert message.context["overlay_active"] == "2"

    # Drugi snapshot dezaktywujący powinien wywołać alert informacyjny.
    snapshot2 = trading_pb2.MetricsSnapshot()
    snapshot2.notes = json.dumps(
        {
            "event": "reduce_motion",
            "active": False,
            "overlay_active": 1,
            "overlay_allowed": 3,
            "fps_target": 120,
        }
    )
    servicer.PushMetrics(snapshot2, None)
    assert len(router.messages) == 2
    assert router.messages[1].severity == "notice"


def test_reduce_motion_alert_sink_ignores_duplicates():
    router = _RecorderRouter()
    sink = ReduceMotionAlertSink(router)
    store = MetricsSnapshotStore(maxlen=4)
    servicer = MetricsServiceServicer(store, sinks=[sink])

    payload = json.dumps({"event": "reduce_motion", "active": True})
    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = payload
    servicer.PushMetrics(snapshot, None)

    duplicate = trading_pb2.MetricsSnapshot()
    duplicate.notes = payload
    servicer.PushMetrics(duplicate, None)

    assert len(router.messages) == 1, (
        "Duplikaty reduce-motion nie powinny generować kolejnych alertów"
    )


def test_overlay_budget_alert_sink_dispatches_alert():
    router = _RecorderRouter()
    sink = OverlayBudgetAlertSink(
        router,
        category="ui.performance.overlay",
        severity_exceeded="critical",
        severity_recovered="notice",
    )
    store = MetricsSnapshotStore(maxlen=8)
    servicer = MetricsServiceServicer(store, sinks=[sink])

    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = json.dumps(
        {
            "event": "overlay_budget",
            "active_overlays": 4,
            "allowed_overlays": 2,
            "reduce_motion": False,
            "fps_target": 120,
        }
    )
    servicer.PushMetrics(snapshot, None)

    assert len(router.messages) == 1
    message = router.messages[0]
    assert message.category == "ui.performance.overlay"
    assert message.severity == "critical"
    assert message.context["exceeded"] == "true"
    assert message.context["active_overlays"] == "4"

    snapshot2 = trading_pb2.MetricsSnapshot()
    snapshot2.notes = json.dumps(
        {
            "event": "overlay_budget",
            "active_overlays": 1,
            "allowed_overlays": 2,
            "reduce_motion": True,
            "disable_secondary_fps": 90,
        }
    )
    servicer.PushMetrics(snapshot2, None)

    assert len(router.messages) == 2
    assert router.messages[1].severity == "notice"
    assert router.messages[1].context["exceeded"] == "false"


def test_overlay_budget_alert_sink_ignores_duplicates():
    router = _RecorderRouter()
    sink = OverlayBudgetAlertSink(router)
    store = MetricsSnapshotStore(maxlen=4)
    servicer = MetricsServiceServicer(store, sinks=[sink])

    payload = json.dumps(
        {
            "event": "overlay_budget",
            "active_overlays": 5,
            "allowed_overlays": 3,
        }
    )
    snapshot = trading_pb2.MetricsSnapshot()
    snapshot.notes = payload
    servicer.PushMetrics(snapshot, None)

    duplicate = trading_pb2.MetricsSnapshot()
    duplicate.notes = payload
    servicer.PushMetrics(duplicate, None)

    assert len(router.messages) == 1, (
        "Duplikaty overlay-budget nie powinny generować kolejnych alertów"
    )


@pytest.mark.timeout(5)
def test_build_metrics_server_enables_ui_alert_sink(tmp_path):
    if UiTelemetryAlertSink is None:
        pytest.skip("Sink alertów telemetrii UI niedostępny")

    from bot_core.runtime.metrics_service import build_metrics_server_from_config
    from bot_core.config.models import MetricsServiceConfig

    ui_log = tmp_path / "ui_alerts.jsonl"
    config = MetricsServiceConfig(
        enabled=True,
        host="127.0.0.1",
        port=0,
        history_size=8,
        log_sink=False,
        ui_alerts_jsonl_path=str(ui_log),
        overlay_alerts=True,
    )

    router = DefaultAlertRouter(audit_log=InMemoryAlertAuditLog())
    channel = _CaptureChannel()
    router.register(channel)

    server = build_metrics_server_from_config(config, alerts_router=router)
    assert server is not None
    server.start()
    try:
        channel_rpc = grpc.insecure_channel(server.address)
        stub = trading_pb2_grpc.MetricsServiceStub(channel_rpc)
        snapshot = trading_pb2.MetricsSnapshot()
        snapshot.notes = json.dumps(
            {
                "event": "overlay_budget",
                "active_overlays": 5,
                "allowed_overlays": 3,
                "reduce_motion": True,
            }
        )
        stub.PushMetrics(snapshot)
        time.sleep(0.1)
    finally:
        server.stop(grace=0)

    assert channel.messages, "Router powinien otrzymać alert z sinka UI"
    assert ui_log.exists()
    lines = [line for line in ui_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "Plik alertów UI powinien zawierać wpis"
    record = json.loads(lines[-1])
    assert record["category"] == "ui.performance.overlay_budget"
    metadata = server.runtime_metadata.get("ui_alerts_sink", {})
    assert metadata.get("active") is True
    assert metadata.get("path")
