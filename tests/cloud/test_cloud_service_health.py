import json
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock

import grpc
import pytest

from bot_core.cloud.config import (
    CloudMarketplaceConfig,
    CloudRuntimeConfig,
    CloudSecurityConfig,
    CloudServerConfig,
)
from bot_core.cloud.security import CloudAuthServicer, CloudAuthorizationError
from bot_core.cloud.service import CloudRuntimeService
from bot_core.config.models import RuntimeAppConfig, RuntimeEntrypointConfig
from bot_core.exchanges.base import AccountSnapshot
from bot_core.execution.base import ExecutionContext
from bot_core.generated import trading_pb2
from bot_core.marketplace import PresetDocument, PresetRepository, PresetSignatureVerification
from bot_core.runtime.pipeline import DailyTrendPipeline
from bot_core.runtime.realtime import DailyTrendRealtimeRunner
from bot_core.security.base import SecretManager
from bot_core.api.server import LocalRuntimeContext, _InMemorySecretStorage


class _FakeContext:
    def __init__(self) -> None:
        self.started = False
        self.retrain_scheduler = type("Sched", (), {"maybe_run": lambda self: None})()
        self.marketplace_repository = object()

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def reload_marketplace_presets(self) -> None:
        pass


class _FakeServer:
    def __init__(
        self,
        context,
        host: str,
        port: int,
        max_workers: int,
        interceptors=None,
        server_credentials: grpc.ServerCredentials | None = None,
    ) -> None:
        assert server_credentials is None
        self._context = context
        self.address = f"{host}:{port or 55052}"
        self.grpc_server = object()

    def start(self) -> None:
        return None

    def stop(self, _timeout: float) -> None:
        return None

    def wait(self) -> None:
        return None


@pytest.fixture()
def _fake_config(tmp_path: Path) -> CloudServerConfig:
    runtime_cfg = CloudRuntimeConfig(config_path=tmp_path / "runtime.yaml", entrypoint="demo")
    marketplace_cfg = CloudMarketplaceConfig(refresh_interval_seconds=1, auto_reload=True)
    security_cfg = CloudSecurityConfig(require_handshake=False)
    return CloudServerConfig(
        host="127.0.0.1",
        port=0,
        runtime=runtime_cfg,
        marketplace=marketplace_cfg,
        security=security_cfg,
    )


def test_cloud_service_writes_health_and_ready(
    tmp_path: Path, _fake_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[dict[str, object]] = []

    def _builder(config_path, entrypoint):
        return _FakeContext()

    monkeypatch.setattr("bot_core.cloud.service.LocalRuntimeServer", _FakeServer)

    ready_file = tmp_path / "ready.json"
    service = CloudRuntimeService(
        _fake_config,
        context_builder=_builder,
        ready_hook=lambda payload: events.append(dict(payload)),
        health_probe_path=tmp_path / "health.json",
    )
    service.start()
    assert events and events[0]["event"] == "ready"
    health_path = tmp_path / "health.json"
    assert health_path.exists()
    snapshot = service.health_snapshot
    assert snapshot["status"] == "ready"
    service.stop()
    assert service.health_snapshot["status"] == "stopped"


def test_cloud_service_can_retry_after_context_builder_fails(
    tmp_path: Path, _fake_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[dict[str, object]] = []
    context = _FakeContext()
    builder = Mock(side_effect=[RuntimeError("synthetic context failure"), context])
    health_path = tmp_path / "health.json"
    monkeypatch.setattr("bot_core.cloud.service.LocalRuntimeServer", _FakeServer)
    service = CloudRuntimeService(
        _fake_config,
        context_builder=builder,
        ready_hook=lambda payload: events.append(dict(payload)),
        health_probe_path=health_path,
    )

    try:
        with pytest.raises(RuntimeError, match="synthetic context failure"):
            service.start()
        assert service.health_snapshot["status"] == "stopped"
        assert service.address is None
        assert service.context is None
        assert not health_path.exists()
        assert not events

        service.start()

        assert builder.call_count == 2
        assert service.context is context
        assert service.health_snapshot["status"] == "ready"
        assert events[-1]["healthStatus"] == "ready"
    finally:
        service.stop()


@pytest.fixture
def _runtime_context(tmp_path: Path) -> LocalRuntimeContext:
    pipeline = Mock(spec_set=DailyTrendPipeline)
    pipeline.controller = SimpleNamespace(
        interval="1h", symbols=("BTCUSDT",), execution_context=Mock(spec_set=ExecutionContext)
    )
    pipeline.execution_service = SimpleNamespace(_markets={})
    pipeline.bootstrap = SimpleNamespace(environment=SimpleNamespace(exchange="PAPER"))
    return LocalRuntimeContext(
        config=Mock(spec_set=RuntimeAppConfig),
        entrypoint=RuntimeEntrypointConfig(environment="paper", bootstrap=False),
        config_path=tmp_path / "runtime.yaml",
        pipeline=pipeline,
        trading_controller=None,
        runner=Mock(spec_set=DailyTrendRealtimeRunner),
        auto_trader=None,
        secret_manager=SecretManager(_InMemorySecretStorage()),
        cloud_health_headers={"x-bot-cloud-health": "0", "x-bot-cloud-last-error": "boom"},
        auth_token="synthetic",
        version="test",
        git_commit=None,
    )


class _AuthorizedRpcContext:
    def __init__(self) -> None:
        self.auth_calls = 0
        self.initial_metadata: list[tuple[str, str]] | None = None
        self.trailing_metadata: list[tuple[str, str]] | None = None

    def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
        self.auth_calls += 1
        return (("authorization", "Bearer synthetic"),)

    def abort(self, code: grpc.StatusCode, details: str) -> NoReturn:
        raise AssertionError(f"Authorized RPC unexpectedly aborted: {code}: {details}")

    def send_initial_metadata(self, metadata: list[tuple[str, str]]) -> None:
        self.initial_metadata = list(metadata)

    def set_trailing_metadata(self, metadata: list[tuple[str, str]]) -> None:
        self.trailing_metadata = list(metadata)


def test_market_data_servicer_propagates_cloud_metadata(
    _runtime_context: LocalRuntimeContext,
) -> None:
    from bot_core.api.server import (
        _MarketDataServicer,
    )  # lokalny import, aby zachować zależności testu

    servicer = _MarketDataServicer(_runtime_context)
    rpc_context = _AuthorizedRpcContext()

    response = servicer.ListTradableInstruments(
        trading_pb2.ListTradableInstrumentsRequest(), rpc_context
    )

    assert rpc_context.auth_calls == 1
    assert len(response.instruments) == 0
    assert rpc_context.initial_metadata == rpc_context.trailing_metadata
    assert rpc_context.initial_metadata == [
        ("x-bot-cloud-health", "0"),
        ("x-bot-cloud-last-error", "boom"),
    ]


def test_order_servicer_propagates_cloud_metadata(_runtime_context: LocalRuntimeContext) -> None:
    from bot_core.api.server import _OrderServicer  # lokalny import, aby zachować zależności testu

    execute = Mock(return_value=SimpleNamespace(order_id="abc", raw_response={}))
    _runtime_context.pipeline.execution_service = SimpleNamespace(execute=execute)
    snapshot = AccountSnapshot(
        balances={"USDT": 1000.0},
        total_equity=1000.0,
        available_margin=1000.0,
        maintenance_margin=0.0,
    )
    _runtime_context.pipeline.controller.account_loader = lambda: snapshot
    servicer = _OrderServicer(_runtime_context)
    rpc_context = _AuthorizedRpcContext()

    request = trading_pb2.SubmitOrderRequest(
        instrument=trading_pb2.Instrument(symbol="BTCUSDT"),
        side=trading_pb2.ORDER_SIDE_BUY,
        quantity=1.0,
        type=trading_pb2.ORDER_TYPE_MARKET,
    )

    response = servicer.SubmitOrder(request, rpc_context)

    assert response.status == trading_pb2.ORDER_STATUS_ACCEPTED
    assert rpc_context.auth_calls == 1
    execute.assert_called_once()
    assert _runtime_context.portfolio_snapshot is snapshot
    assert rpc_context.initial_metadata == rpc_context.trailing_metadata
    assert rpc_context.initial_metadata == [
        ("x-bot-cloud-health", "0"),
        ("x-bot-cloud-last-error", "boom"),
    ]


def test_marketplace_servicer_propagates_cloud_metadata(
    _runtime_context: LocalRuntimeContext,
) -> None:
    from bot_core.api.server import (
        _MarketplaceServicer,
    )  # lokalny import, aby zachować zależności testu

    _runtime_context.cloud_health_headers = {
        "x-bot-cloud-health": "1",
        "x-bot-cloud-last-error": "",
    }
    repository = Mock(spec_set=PresetRepository)
    repository.load_all.return_value = (
        PresetDocument(
            payload={"name": "demo", "metadata": {"id": "preset-1", "version": "v1"}},
            signature=None,
            verification=PresetSignatureVerification(verified=False),
            fmt="json",
        ),
    )
    _runtime_context.marketplace_repository = repository
    servicer = _MarketplaceServicer(_runtime_context)
    rpc_context = _AuthorizedRpcContext()

    response = servicer.ListPresets(trading_pb2.ListMarketplacePresetsRequest(), rpc_context)

    assert rpc_context.auth_calls == 1
    assert len(response.presets) == 1
    assert rpc_context.initial_metadata == rpc_context.trailing_metadata
    assert rpc_context.initial_metadata == [
        ("x-bot-cloud-health", "1"),
        ("x-bot-cloud-last-error", ""),
    ]


def test_invalid_marketplace_repository_results_fail_closed(
    _runtime_context: LocalRuntimeContext,
) -> None:
    repository = Mock(spec_set=PresetRepository)
    repository.load_all.return_value = (object(),)
    repository.export_preset.return_value = (object(), b"synthetic")
    repository.remove.return_value = "indeterminate"
    _runtime_context.marketplace_repository = repository

    assert _runtime_context.list_marketplace_presets() == ()
    with pytest.raises(TypeError, match="must return a preset document and bytes"):
        _runtime_context.export_marketplace_preset("synthetic")
    with pytest.raises(TypeError, match="must return a boolean"):
        _runtime_context.remove_marketplace_preset("synthetic")
    repository.load_all.assert_called_once()


def test_runtime_context_refuses_non_object_strategy_preset(
    _runtime_context: LocalRuntimeContext, tmp_path: Path
) -> None:
    _runtime_context.strategy_presets_dir = tmp_path
    path = tmp_path / "synthetic.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(RuntimeError, match="musi być obiektem JSON"):
        _runtime_context.load_strategy_preset({"path": str(path)})

    assert path.read_text(encoding="utf-8") == "[]"


def test_cloud_auth_servicer_propagates_cloud_metadata() -> None:
    headers = {"x-bot-cloud-health": "0", "x-bot-cloud-last-error": "boom"}

    class _Manager:
        def issue_challenge(
            self, request: trading_pb2.CloudChallengeRequest, *, peer: str | None = None
        ) -> NoReturn:
            raise AssertionError("Challenge issuance is unused in this test")

        def authorize(
            self, request: trading_pb2.CloudAuthRequest, *, peer: str | None = None
        ) -> NoReturn:
            raise CloudAuthorizationError("denied")

    class _RpcContext:
        def peer(self):
            return "ipv4:127.0.0.1:1234"

        def __init__(self) -> None:
            self.initial_metadata: list[tuple[str, str]] | None = None
            self.trailing_metadata: list[tuple[str, str]] | None = None
            self.code = None
            self.details = None

        def send_initial_metadata(self, metadata):
            self.initial_metadata = list(metadata)

        def set_trailing_metadata(self, metadata):
            self.trailing_metadata = list(metadata)

        def set_code(self, code):
            self.code = code

        def set_details(self, details):
            self.details = details

    servicer = CloudAuthServicer(_Manager(), health_headers_provider=lambda: headers)
    rpc_context = _RpcContext()

    response = servicer.AuthorizeClient(trading_pb2.CloudAuthRequest(), rpc_context)

    assert response.authorized is False
    assert rpc_context.code == grpc.StatusCode.PERMISSION_DENIED
    assert rpc_context.initial_metadata == rpc_context.trailing_metadata
    assert rpc_context.initial_metadata == [
        ("x-bot-cloud-health", "0"),
        ("x-bot-cloud-last-error", "boom"),
    ]


def test_runtime_export_and_refresh_only_after_removal(_runtime_context, tmp_path):
    repo = Mock(spec_set=PresetRepository)
    document = Mock(spec=PresetDocument)
    repo.export_preset.return_value = (document, b"verified")
    repo.load_all.return_value = ()
    _runtime_context.marketplace_repository = repo
    assert _runtime_context.export_marketplace_preset("demo") == (document, b"verified")
    repo.remove.return_value = False
    assert not _runtime_context.remove_marketplace_preset("demo")
    repo.load_all.assert_not_called()
    repo.remove.return_value = True
    assert _runtime_context.remove_marketplace_preset("demo")
    repo.load_all.assert_called_once()
    _runtime_context.strategy_presets_dir = tmp_path / "presets"
    assert _runtime_context.list_strategy_presets() == []
    for supplied, expected in [({"version": 1}, {"version": 1}), ("invalid", {})]:
        saved = _runtime_context.save_strategy_preset(
            {"blocks": [{"type": "demo"}], "metadata": supplied}
        )
        assert json.loads(Path(saved["path"]).read_text(encoding="utf-8"))["metadata"] == expected
        loaded = _runtime_context.load_strategy_preset({"path": saved["path"]})
        assert loaded["metadata"] == expected and loaded["path"] == saved["path"]


def test_runtime_rejects_malformed_exporter_url(_runtime_context):
    exporter = SimpleNamespace(metrics_url=None)
    _runtime_context.prometheus_exporter = exporter
    assert _runtime_context.metrics_endpoint is None
    exporter.metrics_url = "http://127.0.0.1:9100"
    assert _runtime_context.metrics_endpoint == exporter.metrics_url
    exporter.metrics_url = 123
    with pytest.raises(TypeError, match="Metrics endpoint"):
        _ = _runtime_context.metrics_endpoint
