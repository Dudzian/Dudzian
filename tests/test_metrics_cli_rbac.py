"""Check standalone Metrics RBAC at the entry point and service boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bot_core.runtime import metrics_service
from bot_core.security.tokens import ServiceTokenValidator
from scripts import run_metrics_service
from tests._metrics_service_helpers import RuntimeServerStub


pytestmark = [
    pytest.mark.requires_trading_stubs,
    pytest.mark.skipif(
        not run_metrics_service.METRICS_RUNTIME_AVAILABLE,
        reason="Metrics CLI wymaga dostępnego runtime gRPC",
    ),
]


def _write_config(tmp_path: Path, **options: object) -> Path:
    path = tmp_path / "core.yaml"
    path.write_text(
        yaml.safe_dump({"runtime": {"metrics_service": {"host": "127.0.0.1", **options}}}),
        encoding="utf-8",
    )
    return path


def _cli_args(config: Path) -> list[str]:
    return ["--core-config", str(config), "--shutdown-after", "0.1"]


@pytest.fixture(autouse=True)
def _disable_ui_sink_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_metrics_service, "UiTelemetryAlertSink", None)


@pytest.fixture
def factory_arguments(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    received: dict[str, object] = {}

    def record_factory(**kwargs: object) -> RuntimeServerStub:
        received.update(kwargs)
        return RuntimeServerStub()

    monkeypatch.setattr(run_metrics_service, "_runtime_create_metrics_server", record_factory)
    return received


def _unexpected_factory(**kwargs: object) -> None:
    pytest.fail("Invalid authentication configuration reached the server factory")


def _rpc_context(credential: str | None) -> SimpleNamespace:
    grpc = pytest.importorskip("grpc")

    def abort(code: object, message: str) -> None:
        assert code == grpc.StatusCode.UNAUTHENTICATED
        raise PermissionError(message)

    return SimpleNamespace(
        invocation_metadata=lambda: (
            (("authorization", f"Bearer {credential}"),) if credential is not None else ()
        ),
        abort=abort,
        set_trailing_metadata=lambda metadata: None,
    )


@pytest.mark.parametrize("ui_args", [[], ["--disable-ui-alerts"]], ids=["default", "no-ui-alerts"])
def test_metrics_cli_passes_rbac_to_the_runtime_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ui_args: list[str],
    factory_arguments: dict[str, object],
) -> None:
    config = _write_config(
        tmp_path,
        rbac_tokens=[
            {"id": "reader", "value": "fixture-reader", "scopes": "metrics.read"},
            {"token_id": "writer", "token_value": "fixture-writer", "scopes": ["metrics.write"]},
        ],
    )
    assert run_metrics_service.main([*_cli_args(config), *ui_args]) == 0

    validator = factory_arguments.get("token_validator")
    assert isinstance(validator, ServiceTokenValidator)
    assert validator.default_scope == "metrics.read"
    assert "auth_token" not in factory_arguments

    trading_pb2 = pytest.importorskip("bot_core.generated.trading_pb2")
    monkeypatch.setattr(metrics_service, "UiTelemetryAlertSink", None)
    monkeypatch.setattr(metrics_service, "UiTelemetryPrometheusExporter", None)
    store = metrics_service.MetricsSnapshotStore(maxlen=4)
    servicer = metrics_service.MetricsServiceServicer(store, token_validator=validator)
    snapshot = trading_pb2.MetricsSnapshot(notes="fixture")
    for rejected in (None, "fixture-reader", "fixture-unknown"):
        with pytest.raises(PermissionError):
            servicer.PushMetrics(snapshot, _rpc_context(rejected))
    assert not store.snapshot_history()

    assert servicer.PushMetrics(snapshot, _rpc_context("fixture-writer")).accepted
    query = trading_pb2.MetricsRequest()
    with pytest.raises(PermissionError):
        next(servicer.StreamMetrics(query, _rpc_context("fixture-writer")))
    stream = servicer.StreamMetrics(query, _rpc_context("fixture-reader"))
    try:
        assert next(stream).notes == "fixture"
    finally:
        stream.close()


def test_metrics_cli_retains_omitted_scope_default(
    tmp_path: Path, factory_arguments: dict[str, object]
) -> None:
    config = _write_config(tmp_path, rbac_tokens={"id": "fixture", "value": "fixture-credential"})
    assert run_metrics_service.main(_cli_args(config)) == 0

    validator = factory_arguments.get("token_validator")
    assert isinstance(validator, ServiceTokenValidator)
    assert validator.validate("fixture-credential", scope="metrics.read") is not None
    assert validator.validate("fixture-credential", scope="metrics.write") is not None
    assert validator.validate("fixture-unknown", scope="metrics.write") is None


@pytest.mark.parametrize("scopes", [None, []], ids=["null", "empty"])
def test_metrics_cli_rejects_invalid_explicit_scopes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    scopes: object,
) -> None:
    config = _write_config(
        tmp_path, rbac_tokens={"id": "fixture", "value": "fixture-credential", "scopes": scopes}
    )
    monkeypatch.setattr(run_metrics_service, "_runtime_create_metrics_server", _unexpected_factory)

    with pytest.raises(SystemExit) as error:
        run_metrics_service.main(_cli_args(config))

    assert error.value.code == 2
    assert "runtime.metrics_service.rbac_tokens[1].scopes" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "error_text"),
    [
        pytest.param(
            {"rbac_tokens": {"id": "fixture", "hash": "unknown:aaa", "scopes": "metrics.read"}},
            "walidatora RBAC",
            id="invalid-validator-config",
        ),
        pytest.param(
            {
                "rbac_tokens": {
                    "id": "fixture",
                    "value": "fixture-credential",
                    "scopes": "metrics.read",
                },
                "auth_token": "fixture-static",
            },
            "RBAC oraz token statyczny",
            id="conflicting-auth-controls",
        ),
    ],
)
def test_metrics_cli_rejects_rbac_if_it_cannot_enforce_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, object],
    error_text: str,
) -> None:
    config = _write_config(tmp_path, **options)
    monkeypatch.setattr(run_metrics_service, "_runtime_create_metrics_server", _unexpected_factory)

    with pytest.raises(SystemExit) as error:
        run_metrics_service.main(_cli_args(config))

    assert error.value.code == 2
    assert error_text in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [{}, {"rbac_tokens": None}, {"rbac_tokens": False}, {"rbac_tokens": []}],
    ids=["omitted", "null", "false", "empty-list"],
)
def test_metrics_cli_can_disable_optional_rbac(
    tmp_path: Path, options: dict[str, object], factory_arguments: dict[str, object]
) -> None:
    config = _write_config(tmp_path, **options)
    assert run_metrics_service.main(_cli_args(config)) == 0
    assert factory_arguments["host"] == "127.0.0.1"
    assert "token_validator" not in factory_arguments
    assert "tls_config" not in factory_arguments


def test_metrics_cli_never_calls_incompatible_factory_for_active_rbac(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _write_config(
        tmp_path,
        rbac_tokens={"id": "fixture", "value": "fixture-credential", "scopes": "metrics.read"},
    )

    def legacy_factory(*, host, port, history_size, enable_logging_sink, sinks):
        pytest.fail("Incompatible runtime factory called under active RBAC")

    monkeypatch.setattr(run_metrics_service, "_runtime_create_metrics_server", legacy_factory)
    with pytest.raises(RuntimeError, match="kompatybilnymi"):
        run_metrics_service.main(_cli_args(config))
