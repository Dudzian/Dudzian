"""Security requirements survive optional MetricsService compatibility calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import run_metrics_service as metrics_cli


def _build(**security):
    return metrics_cli._build_server(
        host="127.0.0.1",
        port=0,
        history_size=4,
        enable_logging_sink=False,
        jsonl_path=None,
        jsonl_fsync=False,
        auth_token=security.get("auth_token"),
        enable_ui_alerts=False,
        ui_alerts_jsonl_path=None,
        tls_config=security.get("tls_config"),
    )


@pytest.mark.parametrize("layer", ["wrapper", "builder"])
@pytest.mark.parametrize(
    "security",
    [
        {"tls_config": {"enabled": True}},
        {"auth_token": "synthetic-token"},
        {"tls_config": {"enabled": True}, "auth_token": "synthetic-token"},
    ],
)
def test_unsupported_security_never_starts_legacy_server(monkeypatch, layer, security):
    calls = []

    def legacy(*, host, port, history_size, enable_logging_sink, sinks):
        calls.append(host)
        return SimpleNamespace()

    if layer == "wrapper":
        monkeypatch.setattr(metrics_cli, "_runtime_create_metrics_server", legacy)
        invoke = lambda: metrics_cli.create_metrics_server(
            host="127.0.0.1",
            port=0,
            history_size=4,
            enable_logging_sink=False,
            sinks=(),
            **security,
        )
    else:
        monkeypatch.setattr(metrics_cli, "create_metrics_server", legacy)
        invoke = lambda: _build(**security)

    with pytest.raises(RuntimeError, match="kompatybilnymi"):
        invoke()
    assert calls == []


@pytest.mark.parametrize("layer", ["wrapper", "builder"])
def test_internal_type_error_is_not_retried_without_security(monkeypatch, layer):
    calls = []

    def broken(**kwargs):
        calls.append(kwargs)
        if kwargs.get("tls_config"):
            raise TypeError("synthetic TLS construction failure")
        return SimpleNamespace()

    if layer == "wrapper":
        monkeypatch.setattr(metrics_cli, "_runtime_create_metrics_server", broken)
        invoke = lambda: metrics_cli.create_metrics_server(tls_config={"enabled": True})
    else:
        monkeypatch.setattr(metrics_cli, "create_metrics_server", broken)
        invoke = lambda: _build(tls_config={"enabled": True})

    with pytest.raises(TypeError, match="TLS construction failure"):
        invoke()
    assert len(calls) == 1


def test_wrapper_retains_security_when_omitting_unsupported_ui_options(monkeypatch):
    tls = {"enabled": True}
    calls = []

    def secure_factory(*, tls_config, auth_token):
        calls.append((tls_config, auth_token))
        return "secure-server"

    monkeypatch.setattr(metrics_cli, "_runtime_create_metrics_server", secure_factory)
    assert (
        metrics_cli.create_metrics_server(
            tls_config=tls,
            auth_token="synthetic-token",
            enable_ui_alerts=True,
        )
        == "secure-server"
    )
    assert calls == [(tls, "synthetic-token")]


def test_builder_retains_legacy_compatibility_without_requested_security(monkeypatch):
    def legacy(*, host, port, history_size, enable_logging_sink, sinks):
        return "legacy-server"

    monkeypatch.setattr(metrics_cli, "create_metrics_server", legacy)
    assert _build() == "legacy-server"


def test_blank_audit_overrides_use_explicit_defaults(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(metrics_cli, "METRICS_RUNTIME_AVAILABLE", False)
    monkeypatch.setenv("RUN_METRICS_SERVICE_UI_ALERTS_AUDIT_PATTERN", "")
    monkeypatch.setenv("RUN_METRICS_SERVICE_UI_ALERTS_AUDIT_RETENTION_DAYS", "")

    assert metrics_cli.main(["--print-config-plan"]) == 0

    plan = json.loads(capsys.readouterr().out)
    entries = {entry["option"]: entry for entry in plan["environment_overrides"]["entries"]}
    assert entries["ui_alerts_audit_pattern"]["note"] == "ui_alerts_audit_pattern_default"
    assert entries["ui_alerts_audit_retention_days"]["note"] == "ui_alerts_audit_retention_default"


def test_malformed_metadata_cannot_publish_or_leak_tokens(caplog):
    import grpc
    from unittest.mock import Mock
    from bot_core.generated import trading_pb2
    from bot_core.runtime.metrics_service import MetricsSnapshotStore, MetricsServiceServicer

    store = MetricsSnapshotStore(maxlen=1)
    token = "synthetic-metrics-token"
    service = MetricsServiceServicer(store, auth_token=token)
    request = trading_pb2.MetricsSnapshot(notes="private-note")
    context = Mock()
    metadata = [(b"authorization", token), ("authorization", token.encode())]
    context.invocation_metadata.return_value = metadata
    with pytest.raises(RuntimeError, match="token"):
        service.PushMetrics(request, context)
    assert context.abort.call_args.args[0] == grpc.StatusCode.UNAUTHENTICATED
    assert not store.snapshot_history()
    metadata.append(("authorization", "Bearer " + token))
    assert service.PushMetrics(request, context).accepted
    assert [s.notes for s in store.snapshot_history()] == ["private-note"]
    assert token not in caplog.text and token not in str(context.abort.call_args)


def test_metrics_capability_denial_precedes_store_and_server(monkeypatch):
    from unittest.mock import Mock
    from bot_core.runtime import metrics_service

    guard, store, listener = Mock(), Mock(), Mock()
    guard.require_module.side_effect = PermissionError("missing capability")
    monkeypatch.setattr(metrics_service, "MetricsSnapshotStore", store)
    monkeypatch.setattr(metrics_service.grpc, "server", listener)
    with pytest.raises(PermissionError, match="missing capability"):
        metrics_service.MetricsServer(capability_guard=guard)
    assert guard.require_module.call_args.args == ("observability_ui",)
    store.assert_not_called()
    listener.assert_not_called()


def test_metrics_attaches_exporter_once_and_propagates_guard(monkeypatch):
    from bot_core.runtime import metrics_service as service
    from bot_core.generated import trading_pb2

    seen = []
    guard = object()

    class Exporter:
        def __init__(self, *, alert_sink, capability_guard):
            assert capability_guard is guard
            self.alert = alert_sink

        def handle_snapshot(self, snapshot):
            seen.append(snapshot.notes)

    monkeypatch.setattr(service, "UiTelemetryPrometheusExporter", Exporter)
    first = service.MetricsServiceServicer(service.MetricsSnapshotStore(), capability_guard=guard)
    (exporter,) = [s for s in first.sinks if isinstance(s, Exporter)]
    second = service.MetricsServiceServicer(
        service.MetricsSnapshotStore(), sinks=[exporter], capability_guard=guard
    )
    assert [s for s in second.sinks if isinstance(s, Exporter)] == [exporter]
    assert second.PushMetrics(trading_pb2.MetricsSnapshot(notes="sample"), None).accepted
    assert seen == ["sample"]
