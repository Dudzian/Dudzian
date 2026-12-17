"""Testy wymuszania licencji dla modułów observability."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot_core.config.models import MetricsServiceConfig
from bot_core.observability import server as observability_server
from bot_core.observability.exporters import LocalPrometheusExporter
from bot_core.observability.hypercare import (
    ObservabilityCycleConfig,
    ObservabilityHypercareCycle,
    SLOOutputConfig,
)
from bot_core.observability.server import start_http_server
from bot_core.observability.ui_metrics import UiTelemetryPrometheusExporter
from bot_core.runtime.metrics_alerts import UiTelemetryAlertSink
from bot_core.runtime import metrics_service
from bot_core.security.capabilities import build_capabilities_from_payload
from bot_core.security.guards import (
    CapabilityGuard,
    LicenseCapabilityError,
    install_capability_guard,
    reset_capability_guard,
    set_capability_guard,
)


@pytest.fixture(autouse=True)
def _reset_guard() -> Iterator[None]:
    reset_capability_guard()
    yield
    reset_capability_guard()


def _install(payload: Mapping[str, object]) -> None:
    capabilities = build_capabilities_from_payload(payload, effective_date=date(2025, 1, 1))
    install_capability_guard(capabilities)


def _observability_guard(enabled: bool) -> CapabilityGuard:
    return CapabilityGuard(
        build_capabilities_from_payload(
            {"edition": "pro", "modules": {"observability_ui": enabled}},
            effective_date=date(2025, 1, 1),
        )
    )


def test_local_exporter_denies_disabled_context_before_bind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_bind(*_args, **_kwargs):
        pytest.fail("Metrics HTTP socket construction ran before capability authorization")

    monkeypatch.setattr(observability_server, "MetricsHTTPServer", unexpected_bind)
    set_capability_guard(_observability_guard(True))
    exporter = LocalPrometheusExporter(capability_guard=_observability_guard(False))

    with pytest.raises(LicenseCapabilityError, match="Observability UI"):
        exporter.start()

    assert exporter.address is None


@pytest.mark.parametrize(
    "context_guard", [_observability_guard(True), None], ids=["licensed", "oem"]
)
def test_local_exporter_uses_own_context_guard(context_guard: CapabilityGuard | None) -> None:
    set_capability_guard(_observability_guard(False))

    with LocalPrometheusExporter(capability_guard=context_guard) as exporter:
        assert exporter.address is not None


def test_metrics_factory_passes_context_guard_to_default_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        metrics_service, "UiTelemetryPrometheusExporter", UiTelemetryPrometheusExporter
    )
    set_capability_guard(_observability_guard(False))
    server = metrics_service.build_metrics_server_from_config(
        MetricsServiceConfig(port=0), capability_guard=_observability_guard(True)
    )
    assert server is not None
    try:
        assert any(
            isinstance(sink, UiTelemetryPrometheusExporter) for sink in server._servicer._sinks
        )
    finally:
        server.stop(grace=0)


def test_start_http_server_requires_observability_module() -> None:
    payload = {
        "edition": "pro",
        "modules": {"observability_ui": False},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    with pytest.raises(LicenseCapabilityError):
        start_http_server(0)


def test_start_http_server_succeeds_with_module_enabled() -> None:
    payload = {
        "edition": "pro",
        "modules": {"observability_ui": True},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    server, thread = start_http_server(0)
    try:
        server.shutdown()
        server.server_close()
    finally:
        thread.join(timeout=1.0)


def test_ui_telemetry_exporter_requires_module() -> None:
    payload = {
        "edition": "pro",
        "modules": {"observability_ui": False},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    with pytest.raises(LicenseCapabilityError):
        UiTelemetryPrometheusExporter()


def test_ui_telemetry_alert_sink_requires_module() -> None:
    payload = {
        "edition": "pro",
        "modules": {"observability_ui": False},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    router = SimpleNamespace(dispatch=lambda *_args, **_kwargs: None)

    with pytest.raises(LicenseCapabilityError):
        UiTelemetryAlertSink(router)  # type: ignore[arg-type]


def test_hypercare_cycle_requires_runtime(tmp_path: Path) -> None:
    payload = {
        "edition": "commercial",
        "modules": {"observability_ui": True},
        "runtime": {"hypercare": False},
        "environments": ["live"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    config = ObservabilityCycleConfig(
        definitions_path=tmp_path / "definitions.json",
        metrics_path=tmp_path / "metrics.json",
        slo=SLOOutputConfig(json_path=tmp_path / "slo.json"),
    )

    cycle = ObservabilityHypercareCycle(config)

    with pytest.raises(LicenseCapabilityError):
        cycle.run()
