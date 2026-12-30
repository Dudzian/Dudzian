"""Configured local RPC authentication protects risk snapshots and streams."""

from __future__ import annotations

from pathlib import Path

import grpc
import pytest

from bot_core.api.server import LocalRuntimeContext, LocalRuntimeServer
from bot_core.generated import trading_pb2, trading_pb2_grpc
from bot_core.runtime.risk_service import RiskSnapshotStore


pytestmark = pytest.mark.requires_trading_stubs


class _ObservedStore(RiskSnapshotStore):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def latest(self):
        self.reads += 1
        return super().latest()

    def history(self):
        self.reads += 1
        return super().history()


@pytest.fixture()
def local_risk_server(request):
    store = _ObservedStore()
    store.append(trading_pb2.RiskState(profile=trading_pb2.RISK_PROFILE_BALANCED))
    context = LocalRuntimeContext(
        config=None,
        entrypoint=None,
        config_path=Path("synthetic-runtime.yaml"),
        pipeline=None,
        trading_controller=None,
        runner=None,
        auto_trader=None,
        secret_manager=None,
        version="synthetic-test",
        git_commit="synthetic-test",
        auth_token=request.param,
        risk_store=store,
    )
    server = LocalRuntimeServer(context, host="127.0.0.1", port=0)
    server.start()
    channel = grpc.insecure_channel(server.address)
    try:
        yield trading_pb2_grpc.RiskServiceStub(channel), store
    finally:
        channel.close()
        server.stop(0)


def _read_risk(stub, method, metadata=()):
    if method == "GetRiskState":
        return stub.GetRiskState(trading_pb2.RiskStateRequest(), metadata=metadata, timeout=2)
    stream = stub.StreamRiskState(trading_pb2.RiskStateRequest(), metadata=metadata, timeout=2)
    try:
        return next(stream)
    finally:
        stream.cancel()


@pytest.mark.parametrize("local_risk_server", ["synthetic-local-token"], indirect=True)
@pytest.mark.parametrize("method", ["GetRiskState", "StreamRiskState"])
@pytest.mark.parametrize(
    "metadata",
    [(), (("authorization", "Bearer wrong-token"),), (("x-local-auth", "wrong-token"),)],
)
def test_risk_denies_missing_or_invalid_auth_before_store_access(
    local_risk_server, method, metadata
):
    stub, store = local_risk_server
    with pytest.raises(grpc.RpcError) as error:
        _read_risk(stub, method, metadata)
    assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED
    assert store.reads == 0


@pytest.mark.parametrize("local_risk_server", ["synthetic-local-token"], indirect=True)
@pytest.mark.parametrize("method", ["GetRiskState", "StreamRiskState"])
@pytest.mark.parametrize(
    "metadata",
    [
        (("authorization", "Bearer synthetic-local-token"),),
        (("x-local-auth", "synthetic-local-token"),),
    ],
)
def test_risk_accepts_existing_local_auth_metadata(local_risk_server, method, metadata):
    stub, store = local_risk_server
    assert _read_risk(stub, method, metadata).profile == trading_pb2.RISK_PROFILE_BALANCED
    assert store.reads == 1


@pytest.mark.parametrize("local_risk_server", [None], indirect=True)
@pytest.mark.parametrize("method", ["GetRiskState", "StreamRiskState"])
def test_risk_retains_explicitly_unconfigured_local_auth(local_risk_server, method):
    stub, store = local_risk_server
    assert _read_risk(stub, method).profile == trading_pb2.RISK_PROFILE_BALANCED
    assert store.reads == 1
