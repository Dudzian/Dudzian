"""Private independent validation: real client, real manager and streaming RPC."""

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest

from bot_core.cloud import security
from bot_core.cloud.config import CloudAllowedClientConfig, CloudSecurityConfig
from bot_core.cloud.security import CloudAuthInterceptor, CloudAuthServicer, CloudSecurityManager
from bot_core.generated import trading_pb2_grpc
from bot_core.runtime.cloud_client import (
    CloudClientOptions,
    LicenseIdentity,
    perform_cloud_handshake,
)


def test_real_client_stream_rechecks_ttl_after_blocking_license_even_if_wall_clock_rolls_back(
    tmp_path, monkeypatch
):
    state = {"elapsed": 1000.0, "wall": datetime(2026, 11, 22, tzinfo=timezone.utc)}
    blocked, release = threading.Event(), threading.Event()
    license_started, license_release = threading.Event(), threading.Event()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state["wall"]

    class License:
        advance = False

        def load_from_file(self, *args, **kwargs):
            if self.advance:
                self.advance = False
                license_started.set()
                assert license_release.wait(5)
            return SimpleNamespace(capabilities=SimpleNamespace(license_id="TEST-ONLY"))

    monkeypatch.setattr(security, "time", SimpleNamespace(monotonic=lambda: state["elapsed"]))
    monkeypatch.setattr(security, "datetime", Clock)
    license_service = License()
    manager = CloudSecurityManager(
        CloudSecurityConfig(
            require_handshake=True,
            session_ttl_seconds=60,
            audit_log_path=tmp_path / "audit.jsonl",
            allowed_clients=(
                CloudAllowedClientConfig(
                    "TEST-ONLY",
                    "TEST-HWID",
                    b"synthetic-only",
                    license_bundle_path=tmp_path / "fixture.lic",
                ),
            ),
        ),
        license_service=license_service,
    )

    def output(request, context):
        yield b"first"
        blocked.set()
        assert release.wait(5)
        yield b"second"

    server = grpc.server(
        ThreadPoolExecutor(max_workers=2), interceptors=[CloudAuthInterceptor(manager)]
    )
    trading_pb2_grpc.add_CloudAuthServiceServicer_to_server(CloudAuthServicer(manager), server)
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "audit.Stream", {"Items": grpc.unary_stream_rpc_method_handler(output)}
            ),
        )
    )
    port = server.add_insecure_port("127.0.0.1:0")
    assert port
    server.start()
    address = f"127.0.0.1:{port}"
    try:
        result = perform_cloud_handshake(
            CloudClientOptions(
                Path("synthetic.yaml"), SimpleNamespace(address=address), [], None, None
            ),
            LicenseIdentity("TEST-ONLY", "TEST-HWID"),
            license_secret=b"synthetic-only",
            secret_path=None,
            timeout=5,
        )
        assert result.status == "ok"
        assert result.session_token
        with grpc.insecure_channel(address, options=[("grpc.enable_http_proxy", 0)]) as channel:
            stream = channel.unary_stream("/audit.Stream/Items")(
                b"request",
                metadata=(("authorization", f"CloudSession {result.session_token}"),),
                timeout=5,
            )
            assert next(stream) == b"first"
            assert blocked.wait(5)
            license_service.advance = True
            release.set()
            with ThreadPoolExecutor(max_workers=1) as reader:
                response = reader.submit(next, stream)
                try:
                    assert license_started.wait(5)
                    state["elapsed"] += 61
                    state["wall"] -= timedelta(hours=1)
                finally:
                    license_release.set()
                with pytest.raises(grpc.RpcError) as denied:
                    response.result(timeout=5)
                assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED
            assert result.session_token not in manager._sessions
    finally:
        release.set()
        license_release.set()
        server.stop(0).wait()
