"""Every registered local RPC respects configured transport metadata auth."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from google.protobuf import empty_pb2

from bot_core.api.server import LocalRuntimeContext, LocalRuntimeGateway, LocalRuntimeServer
from bot_core.generated import trading_pb2 as pb
from bot_core.generated import trading_pb2_grpc as rpc
from bot_core.runtime.risk_service import RiskSnapshotStore


pytestmark = pytest.mark.requires_trading_stubs

# Exact inventory of the seven services registered by LocalRuntimeServer,
# including conditional Risk and Marketplace registration. No live runtime starts.
_METHODS = [
    (rpc.MarketDataServiceStub, "GetOhlcvHistory", pb.GetOhlcvHistoryRequest, False),
    (rpc.MarketDataServiceStub, "StreamOhlcv", pb.StreamOhlcvRequest, True),
    (
        rpc.MarketDataServiceStub,
        "ListTradableInstruments",
        pb.ListTradableInstrumentsRequest,
        False,
    ),
    (rpc.OrderServiceStub, "SubmitOrder", pb.SubmitOrderRequest, False),
    (rpc.OrderServiceStub, "CancelOrder", pb.CancelOrderRequest, False),
    (rpc.RiskServiceStub, "GetRiskState", pb.RiskStateRequest, False),
    (rpc.RiskServiceStub, "StreamRiskState", pb.RiskStateRequest, True),
    (rpc.MetricsServiceStub, "StreamMetrics", pb.MetricsRequest, True),
    (rpc.MetricsServiceStub, "PushMetrics", pb.MetricsSnapshot, False),
    (rpc.RuntimeServiceStub, "ListDecisions", pb.ListDecisionsRequest, False),
    (rpc.RuntimeServiceStub, "StreamDecisions", pb.StreamDecisionsRequest, True),
    (rpc.HealthServiceStub, "Check", empty_pb2.Empty, False),
    (rpc.MarketplaceServiceStub, "ListPresets", pb.ListMarketplacePresetsRequest, False),
    (rpc.MarketplaceServiceStub, "ImportPreset", pb.ImportMarketplacePresetRequest, False),
    (rpc.MarketplaceServiceStub, "ExportPreset", pb.ExportMarketplacePresetRequest, False),
    (rpc.MarketplaceServiceStub, "RemovePreset", pb.RemoveMarketplacePresetRequest, False),
    (rpc.MarketplaceServiceStub, "ActivatePreset", pb.ActivateMarketplacePresetRequest, False),
]
_NEWLY_GUARDED = [
    case
    for case in _METHODS
    if case[1]
    in {
        "GetOhlcvHistory",
        "StreamOhlcv",
        "ListTradableInstruments",
        "StreamMetrics",
        "PushMetrics",
        "Check",
    }
]


@pytest.fixture()
def local_runtime_context():
    calls = []

    def fetch_ohlcv(payload):
        calls.append(payload)
        return SimpleNamespace(
            columns=("timestamp", "open", "high", "low", "close", "volume"),
            rows=((1000, 1, 2, 1, 2, 3),),
        )

    pipeline = SimpleNamespace(
        controller=SimpleNamespace(symbols=("SYNTHETIC/TEST",), interval="1m"),
        bootstrap=SimpleNamespace(environment=SimpleNamespace(exchange="SYNTHETIC")),
        execution_service=SimpleNamespace(_markets={}),
        data_source=SimpleNamespace(fetch_ohlcv=fetch_ohlcv),
    )
    store = RiskSnapshotStore()
    store.append(pb.RiskState(profile=pb.RISK_PROFILE_BALANCED))
    context = LocalRuntimeContext(
        config=None,
        entrypoint=None,
        config_path=Path("synthetic-runtime.yaml"),
        pipeline=pipeline,
        trading_controller=None,
        runner=None,
        auto_trader=None,
        secret_manager=None,
        version="synthetic-test",
        git_commit="synthetic-test",
        risk_store=store,
        marketplace_repository=object(),
    )
    return context, calls


@pytest.fixture()
def local_rpc_server(request, local_runtime_context):
    context, calls = local_runtime_context
    context.auth_token = request.param
    server = LocalRuntimeServer(context, host="127.0.0.1", port=0)
    server.start()
    channel = grpc.insecure_channel(server.address)
    try:
        yield channel, calls, request.param
    finally:
        channel.close()
        server.stop(0)


def _invoke(channel, case, metadata):
    stub, method, request, streaming = case
    call = getattr(stub(channel), method)(request(), metadata=metadata, timeout=2)
    if not streaming:
        return call
    try:
        return next(call)
    finally:
        call.cancel()


@pytest.mark.parametrize("local_rpc_server", ["synthetic-token"], indirect=True)
@pytest.mark.parametrize("case", _METHODS, ids=[case[1] for case in _METHODS])
@pytest.mark.parametrize("metadata", [(), (("authorization", "Bearer wrong-token"),)])
def test_all_registered_local_methods_refuse_unauthenticated_calls(
    local_rpc_server, case, metadata
):
    channel, calls, _ = local_rpc_server
    with pytest.raises(grpc.RpcError) as error:
        _invoke(channel, case, metadata)
    assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED
    assert calls == []


@pytest.mark.parametrize("local_rpc_server", ["synthetic-token", None], indirect=True)
@pytest.mark.parametrize("case", _NEWLY_GUARDED, ids=[case[1] for case in _NEWLY_GUARDED])
def test_newly_guarded_methods_preserve_authorized_and_unconfigured_calls(local_rpc_server, case):
    channel, _, token = local_rpc_server
    metadata = (("authorization", "Bearer synthetic-token"),) if token else ()
    assert _invoke(channel, case, metadata) is not None


def test_local_gateway_refuses_history_limit_on_stream(
    local_runtime_context: tuple[LocalRuntimeContext, list[object]],
) -> None:
    context, calls = local_runtime_context
    gateway = LocalRuntimeGateway(context)

    with pytest.raises(ValueError, match="limit is available only for OHLCV history"):
        gateway.dispatch("market_data.stream_ohlcv", {"limit": 1})

    assert calls == []


def test_local_history_forwards_exact_window_and_limit(local_runtime_context):
    context, calls = local_runtime_context
    gateway = LocalRuntimeGateway(context)
    result = gateway.dispatch(
        "market_data.get_ohlcv_history",
        {
            "symbol": "SYNTHETIC/TEST",
            "granularity": "PT5M",
            "limit": 1,
            "start_ms": 1001,
            "end_ms": 60007,
        },
    )
    (request,) = calls
    assert (request.interval, request.limit, request.start, request.end) == ("5m", 1, 1001, 60007)
    assert len(result["candles"]) == 1 and result["has_more"] is False
    with pytest.raises(ValueError):
        gateway.dispatch("market_data.get_ohlcv_history", {"limit": "invalid"})
    assert len(calls) == 1
    default = gateway.dispatch("market_data.get_ohlcv_history", {})
    assert calls[-1].limit == 250 and calls[-1].end - calls[-1].start == 250 * 60_000
    stream = gateway.dispatch("market_data.stream_ohlcv", {})
    assert stream["snapshot"] == stream["updates"] == default["candles"]


def test_secure_bind_failure_and_cancel_before_start(local_runtime_context, monkeypatch):
    from unittest.mock import Mock
    from bot_core.runtime.startup import StartupCancelled, StartupGate

    context, _ = local_runtime_context
    listener = Mock()
    monkeypatch.setattr(grpc, "server", lambda *args, **kwargs: listener)
    credentials = object()
    listener.add_secure_port.return_value = 0
    with pytest.raises(RuntimeError, match="zbindować"):
        LocalRuntimeServer(context, server_credentials=credentials)
    listener.add_secure_port.assert_called_once_with("127.0.0.1:0", credentials)
    listener.add_insecure_port.assert_not_called()
    listener.add_secure_port.return_value = 50001
    server = LocalRuntimeServer(context, server_credentials=credentials)
    gate = StartupGate()
    server.bind_start_cancellation(gate)
    gate.cancel()
    with pytest.raises(StartupCancelled):
        server.start()
    listener.start.assert_not_called()


def test_runtime_decision_timestamps_require_datetimes():
    from google.protobuf.timestamp_pb2 import Timestamp
    from bot_core.api.server import _RuntimeServicer

    filters = SimpleNamespace(since=Timestamp(seconds=1), until=Timestamp(seconds=2))
    assert _RuntimeServicer._filters_to_mapping(filters) == {
        "since": "1970-01-01T00:00:01Z",
        "until": "1970-01-01T00:00:02Z",
    }
    filters.since = SimpleNamespace(seconds=1, nanos=0, ToDatetime=lambda: "invalid")
    with pytest.raises(TypeError, match="datetime"):
        _RuntimeServicer._filters_to_mapping(filters)


def test_decision_normalization_and_empty_router_state(monkeypatch):
    from bot_core.api import server

    router = server.DefaultAlertRouterStub()
    assert router.health_snapshot() == {}
    monkeypatch.setattr(server, "normalize_decision_journal_entry", lambda value: value)
    assert server._normalize_decision_record({"event": "refused"}) == {"event": "refused"}
    with pytest.raises(TypeError, match="mapping"):
        server._normalize_decision_record(["invalid"])
