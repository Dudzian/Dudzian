"""The public two-RPC handshake has one deadline and requires an actual token."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bot_core.generated import trading_pb2 as pb
from bot_core.runtime import cloud_client


def _invoke(monkeypatch, *, elapsed=0.4, token="synthetic-session", timeout=1.0):
    clock = [100.0]
    calls = []

    class Stub:
        def __init__(self, channel):
            pass

        def IssueChallenge(self, request, **kwargs):
            calls.append(("challenge", kwargs["timeout"]))
            clock[0] += elapsed
            return pb.CloudChallengeResponse(nonce="synthetic-nonce", ttl_seconds=60)

        def AuthorizeClient(self, request, **kwargs):
            calls.append(("proof", kwargs["timeout"]))
            return pb.CloudAuthResponse(authorized=True, session_token=token)

    monkeypatch.setattr(
        cloud_client, "time", SimpleNamespace(monotonic=lambda: clock[0]), raising=False
    )
    monkeypatch.setattr(
        cloud_client,
        "_build_channel",
        lambda *_: SimpleNamespace(close=lambda: calls.append(("closed", None))),
    )
    monkeypatch.setattr(cloud_client.trading_pb2_grpc, "CloudAuthServiceStub", Stub)
    monkeypatch.setattr(cloud_client, "sign_license_payload", lambda *args, **kwargs: {})
    options = cloud_client.CloudClientOptions(Path("unused"), SimpleNamespace(), [], None, None)
    result = cloud_client.perform_cloud_handshake(
        options, cloud_client.LicenseIdentity("TEST-ONLY", "TEST-HWID"), timeout=timeout
    )
    return result, calls


def test_both_rpc_phases_share_one_timeout(monkeypatch):
    result, calls = _invoke(monkeypatch)
    assert result.status == "ok"
    assert calls[0] == ("challenge", 1.0)
    assert calls[1][0] == "proof"
    assert calls[1][1] == pytest.approx(0.6)
    assert calls[-1] == ("closed", None)


@pytest.mark.parametrize("elapsed", [1.0, float("nan"), float("inf"), -0.1])
def test_expired_or_invalid_deadline_never_sends_proof(monkeypatch, elapsed):
    result, calls = _invoke(monkeypatch, elapsed=elapsed)
    assert result.status == "error"
    assert not any(name == "proof" for name, _ in calls)
    assert calls[-1] == ("closed", None)


@pytest.mark.parametrize("timeout", [None, False, -1, 0, float("nan"), float("inf")])
def test_invalid_timeout_never_allocates_channel_or_calls_auth(monkeypatch, timeout):
    result, calls = _invoke(monkeypatch, timeout=timeout)
    assert result.status == "error"
    assert calls == []


def test_authorized_flag_without_session_token_is_not_success(monkeypatch):
    result, calls = _invoke(monkeypatch, token="")
    assert result.status == "denied"
    assert not result.session_token
    assert calls[-1] == ("closed", None)
