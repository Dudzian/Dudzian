from __future__ import annotations

import base64
import json
import sys
from types import ModuleType, SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from nacl.signing import SigningKey

from bot_core.auto_trader.paper_app import PaperAutoTradeApp
from bot_core.reporting.paper import generate_daily_paper_report
from bot_core.runtime.bootstrap import build_alert_channels
from bot_core.security.capabilities import build_capabilities_from_payload
from bot_core.security.fingerprint import SecuritySignals
from bot_core.security.guards import (
    LicenseCapabilityError,
    get_capability_guard,
    install_capability_guard,
    reset_capability_guard,
)


class _DummySecretManager:
    def load_secret_value(self, *_args: Any, **_kwargs: Any) -> str:
        return "{}"


class _StubExecutionService:
    def ledger(self) -> list[dict[str, object]]:
        return []


@pytest.fixture(autouse=True)
def _reset_guard() -> Iterator[None]:
    reset_capability_guard()
    yield
    reset_capability_guard()


def _install(payload: dict[str, Any]) -> None:
    effective_date = datetime.now(timezone.utc).date()
    capabilities = build_capabilities_from_payload(payload, effective_date=effective_date)
    install_capability_guard(capabilities)


def test_build_alert_channels_requires_advanced_module(tmp_path: Path) -> None:
    payload = {
        "edition": "pro",
        "modules": {"alerts_advanced": False},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)
    core_config = SimpleNamespace(
        telegram_channels={},
        email_channels={},
        sms_providers={},
        signal_channels={},
        whatsapp_channels={},
        messenger_channels={},
    )
    environment = SimpleNamespace(
        name="paper",
        data_cache_path=str(tmp_path),
        alert_channels=("sms:critical",),
        alert_audit=None,
        alert_throttle=None,
        offline_mode=False,
    )
    secret_manager = _DummySecretManager()

    with pytest.raises(LicenseCapabilityError):
        build_alert_channels(
            core_config=core_config,
            environment=environment,
            secret_manager=secret_manager,
        )


def test_generate_daily_paper_report_requires_reporting_module(tmp_path: Path) -> None:
    payload = {
        "edition": "pro",
        "modules": {"reporting_pro": False},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)
    execution_service = _StubExecutionService()

    with pytest.raises(LicenseCapabilityError):
        generate_daily_paper_report(
            execution_service=execution_service,
            output_dir=tmp_path,
            tz=timezone.utc,
        )


def test_paper_auto_trade_app_requires_auto_trader_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "edition": "pro",
        "runtime": {"auto_trader": False},
        "modules": {"futures": True},
        "environments": ["paper"],
        "exchanges": {"binance_spot": True},
    }
    _install(payload)

    fake_module = ModuleType("nacl")
    fake_exceptions = ModuleType("nacl.exceptions")
    setattr(fake_exceptions, "BadSignatureError", Exception)
    fake_signing = ModuleType("nacl.signing")

    class _VerifyKey:
        def verify(self, *_args: object, **_kwargs: object) -> None:
            return None

    setattr(fake_signing, "VerifyKey", lambda *_args, **_kwargs: _VerifyKey())
    setattr(fake_module, "exceptions", fake_exceptions)
    setattr(fake_module, "signing", fake_signing)
    monkeypatch.setitem(sys.modules, "nacl", fake_module)
    monkeypatch.setitem(sys.modules, "nacl.exceptions", fake_exceptions)
    monkeypatch.setitem(sys.modules, "nacl.signing", fake_signing)

    with pytest.raises(LicenseCapabilityError):
        PaperAutoTradeApp(enable_gui=False, use_dummy_feed=False)

    for name in ("nacl", "nacl.exceptions", "nacl.signing"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def test_paper_app_requires_the_guard_attached_to_its_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install({"runtime": {"auto_trader": False}, "environments": ["paper"]})
    legacy_guard = get_capability_guard()
    assert legacy_guard is not None
    context = SimpleNamespace(capability_guard=None, license_capabilities=legacy_guard.capabilities)

    def unexpected_standalone_lookup() -> None:
        pytest.fail("A context-bound launcher consulted the standalone guard")

    monkeypatch.setattr(
        "bot_core.auto_trader.paper_app.get_capability_guard", unexpected_standalone_lookup
    )

    with pytest.raises(LicenseCapabilityError, match="AutoTrader"):
        PaperAutoTradeApp(enable_gui=False, use_dummy_feed=False, bootstrap_context=context)

    assert get_capability_guard() is legacy_guard


def test_standalone_paper_app_keeps_its_verified_guard_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    signing_key = SigningKey.generate()
    bundle_path = tmp_path / "standalone-license.json"
    payload = json.dumps(
        {
            "license_id": "standalone-fixture",
            "runtime": {"auto_trader": True},
            "environments": ["paper"],
        }
    ).encode()
    bundle_path.write_text(
        json.dumps(
            {
                "payload_b64": base64.b64encode(payload).decode("ascii"),
                "signature_b64": base64.b64encode(signing_key.sign(payload).signature).decode(
                    "ascii"
                ),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DUDZIAN_SECURITY_SKIP", raising=False)
    monkeypatch.setenv("BOT_CORE_LICENSE_PATH", str(bundle_path))
    monkeypatch.setenv("BOT_CORE_LICENSE_PUBLIC_KEY", signing_key.verify_key.encode().hex())
    monkeypatch.setattr("bot_core.security.hwid.HwIdProvider.read", lambda _self: "fixture-hwid")
    monkeypatch.setattr(
        "bot_core.security.guards.collect_security_signals", lambda: SecuritySignals({}, ())
    )
    launcher = PaperAutoTradeApp.__new__(PaperAutoTradeApp)
    launcher.bootstrap_context = None

    path, capabilities, guard, notice = launcher._load_license_context()

    assert path == bundle_path
    assert guard is not None and guard.capabilities is capabilities
    guard.require_runtime("auto_trader")
    assert not notice
    assert get_capability_guard() is None
