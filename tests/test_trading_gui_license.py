from __future__ import annotations

from datetime import date
import sys
import types
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock

import pytest

from bot_core.runtime.paths import DesktopAppPaths
from bot_core.security.capabilities import build_capabilities_from_payload
from bot_core.security.guards import CapabilityGuard

if "reporting" not in sys.modules:
    reporting_stub = types.ModuleType("reporting")

    class _StubReporter:
        def __init__(self, db_path: str | None = None, **_: object) -> None:
            self.db_path = db_path

        def log_trade(self, *args: object, **kwargs: object) -> None:
            return None

        def export_to_pdf(self, *args: object, **kwargs: object) -> None:
            return None

    setattr(reporting_stub, "EnhancedReporting", _StubReporter)
    setattr(reporting_stub, "TradeInfo", dict)
    sys.modules["reporting"] = reporting_stub

from bot_core.ui.trading.controller import TradingSessionController
from bot_core.ui.trading.license_context import COMMUNITY_NOTICE, build_license_ui_context
from bot_core.ui.trading.state import AppState


class DummyVar:
    def __init__(self, value: object = "") -> None:
        self._value = value

    def get(self) -> object:
        return self._value

    def set(self, value: object) -> None:
        self._value = value


def _paths() -> DesktopAppPaths:
    base = Path(".")
    return DesktopAppPaths(
        app_root=base,
        logs_dir=base,
        text_log_file=base / "trading.log",
        db_file=base / "trading.db",
        open_positions_file=base / "open_positions.json",
        favorites_file=base / "favorites.json",
        presets_dir=base,
        models_dir=base,
        keys_file=base / "keys.enc",
        salt_file=base / "salt.bin",
        secret_vault_file=base / "api_keys.vault",
    )


def _build_state(
    *,
    network: str = "Live",
    mode: str = "Spot",
    guard: CapabilityGuard | None = None,
    capabilities=None,
    notify_error: Callable[[str, str], None] | None = None,
) -> AppState:
    return AppState(
        paths=_paths(),
        runtime_metadata=None,
        symbol=DummyVar("BTC/USDT"),
        network=DummyVar(network),
        mode=DummyVar(mode),
        timeframe=DummyVar("1m"),
        fraction=DummyVar(0.1),
        paper_balance=DummyVar("10000"),
        account_balance=DummyVar("0"),
        status=DummyVar(""),
        license_capabilities=capabilities,
        capability_guard=guard,
        license_summary=DummyVar(""),
        license_notice=DummyVar(""),
        notify_error=notify_error,
    )


def _make_controller(state: AppState) -> TradingSessionController:
    class StubController(TradingSessionController):
        def ensure_exchange(self) -> object:
            return MagicMock()

    return StubController(
        state,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
    )


def test_build_license_ui_context_for_pro_license() -> None:
    payload = {
        "edition": "pro",
        "environments": ["demo", "paper", "live"],
        "modules": {
            "futures": True,
            "observability_ui": True,
        },
        "runtime": {"auto_trader": True},
        "maintenance_until": "2026-07-01",
        "license_id": "DUD-1",
        "holder": {"name": "ACME"},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date(2025, 7, 1))
    context = build_license_ui_context(capabilities)

    assert context.live_enabled is True
    assert context.futures_enabled is True
    assert context.auto_trader_enabled is True
    assert "Licencja: Pro" in context.summary
    assert "Licencja aktywna" in context.notice


def test_build_license_ui_context_when_license_missing() -> None:
    context = build_license_ui_context(None)
    assert context.live_enabled is False
    assert context.futures_enabled is False
    assert context.auto_trader_enabled is False
    assert context.notice == COMMUNITY_NOTICE


def test_build_license_ui_context_flags_missing_modules() -> None:
    payload = {
        "edition": "standard",
        "environments": ["demo", "paper"],
        "modules": {
            "futures": False,
            "observability_ui": False,
        },
        "runtime": {"auto_trader": False},
        "maintenance_until": "2024-01-01",
        "trial": {"enabled": True, "expires_at": "2023-12-01"},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date(2025, 1, 2))
    context = build_license_ui_context(capabilities)

    assert context.live_enabled is False
    assert context.futures_enabled is False
    assert context.auto_trader_enabled is False
    assert context.maintenance_active is False
    assert "Dodaj moduł Futures" in context.notice
    assert "Licencja nie obejmuje modułu AutoTrader" in context.notice
    assert "Licencja wygasła" in context.notice


def test_controller_blocks_live_without_permission() -> None:
    payload = {
        "edition": "standard",
        "environments": ["demo", "paper"],
        "modules": {"futures": True},
        "runtime": {"auto_trader": True},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date.today())
    guard = CapabilityGuard(capabilities)
    notifications: list[tuple[str, str]] = []
    state = _build_state(
        network="Live",
        guard=guard,
        capabilities=capabilities,
        notify_error=lambda title, message: notifications.append((title, message)),
    )
    controller = _make_controller(state)

    controller.start()

    assert state.running is False
    assert "Tryb live" in str(state.status.get())
    assert controller._reserved_slot is None
    assert notifications
    assert notifications[0][0] == "Licencja"


def test_controller_reserves_and_releases_slot() -> None:
    payload = {
        "edition": "pro",
        "environments": ["demo", "paper", "live"],
        "modules": {"futures": True},
        "runtime": {"auto_trader": True},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date.today())
    guard = CapabilityGuard(capabilities)
    notifications: list[tuple[str, str]] = []
    state = _build_state(
        network="Live",
        guard=guard,
        capabilities=capabilities,
        notify_error=lambda title, message: notifications.append((title, message)),
    )
    controller = _make_controller(state)

    controller.start()
    assert state.running is True
    assert controller._reserved_slot == "live_controller"
    assert guard._slots["live_controller"] == 1

    controller.stop()
    assert state.running is False
    assert guard._slots["live_controller"] == 0
    assert notifications == []


def test_controller_uses_the_initial_session_guard_through_stop_and_restart() -> None:
    capabilities = build_capabilities_from_payload(
        {"runtime": {"auto_trader": True}, "environments": ["paper"]},
        effective_date=date.today(),
    )
    guard = CapabilityGuard(capabilities)
    replacement = CapabilityGuard(
        build_capabilities_from_payload(
            {"runtime": {"auto_trader": False}, "environments": ["paper"]},
            effective_date=date.today(),
        )
    )
    state = _build_state(network="Paper", capabilities=capabilities)
    controller = _make_controller(state)
    state.capability_guard = guard

    controller.start()
    assert state.running
    assert guard._slots["paper_controller"] == 1
    state.capability_guard = replacement

    controller.stop()
    assert not state.running
    assert guard._slots["paper_controller"] == 0
    controller.start()
    assert state.running
    assert guard._slots["paper_controller"] == 1
    assert replacement._slots["paper_controller"] == 0
    controller.stop()


def test_controller_requires_a_guard_when_state_declares_a_license(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capabilities = build_capabilities_from_payload(
        {"runtime": {"auto_trader": True}, "environments": ["paper"]},
        effective_date=date.today(),
    )
    state = _build_state(network="Paper", capabilities=capabilities)
    controller = _make_controller(state)
    ensure_exchange = MagicMock()
    monkeypatch.setattr(controller, "ensure_exchange", ensure_exchange)

    def unexpected_standalone_lookup() -> None:
        pytest.fail("A controller with an attached license consulted the standalone guard")

    monkeypatch.setattr(
        "bot_core.ui.trading.controller.get_capability_guard", unexpected_standalone_lookup
    )

    controller.start()

    assert not state.running
    assert "strażnika" in str(state.status.get())
    ensure_exchange.assert_not_called()


def test_controller_blocks_futures_without_module() -> None:
    payload = {
        "edition": "pro",
        "environments": ["demo", "paper"],
        "modules": {"futures": False},
        "runtime": {"auto_trader": True},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date.today())
    guard = CapabilityGuard(capabilities)
    notifications: list[tuple[str, str]] = []
    state = _build_state(
        network="Testnet",
        mode="Futures",
        guard=guard,
        capabilities=capabilities,
        notify_error=lambda title, message: notifications.append((title, message)),
    )
    controller = _make_controller(state)

    controller.start()

    assert state.running is False
    assert "Dodaj moduł Futures" in str(state.status.get())
    assert controller._reserved_slot is None
    assert notifications
    assert notifications[0][0] == "Licencja"


def test_controller_blocks_autotrader_when_disabled() -> None:
    payload = {
        "edition": "standard",
        "environments": ["demo", "paper"],
        "modules": {"futures": True},
        "runtime": {"auto_trader": False},
    }
    capabilities = build_capabilities_from_payload(payload, effective_date=date.today())
    guard = CapabilityGuard(capabilities)
    notifications: list[tuple[str, str]] = []
    state = _build_state(
        network="Testnet",
        mode="Spot",
        guard=guard,
        capabilities=capabilities,
        notify_error=lambda title, message: notifications.append((title, message)),
    )
    controller = _make_controller(state)

    controller.start()

    assert state.running is False
    assert "AutoTrader" in str(state.status.get())
    assert controller._reserved_slot is None
    assert notifications
    assert notifications[0][0] == "Licencja"
