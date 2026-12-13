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
