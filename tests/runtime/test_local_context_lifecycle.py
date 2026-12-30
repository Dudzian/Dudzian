from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, cast

import pytest

from bot_core.api import server


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_builder_closes_owned_bootstrap_on_failure(
    monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    calls = []
    bootstrap = SimpleNamespace(close=lambda: calls.append("close"))
    pipeline = SimpleNamespace(bootstrap=bootstrap, controller=SimpleNamespace())

    def fail_after_pipeline(*args: object) -> None:
        raise error_type("failed after pipeline")

    monkeypatch.setattr(server, "build_daily_trend_pipeline", lambda **kwargs: pipeline)
    monkeypatch.setattr(server, "create_trading_controller", fail_after_pipeline)

    config_path = Path(__file__).resolve().parents[2] / "config" / "runtime.yaml"
    with pytest.raises(error_type, match="failed after pipeline"):
        server.build_local_runtime_context(config_path=config_path)
    assert calls == ["close"]


def _make_context(
    tmp_path: Path, calls: list[str], *, start: Callable[[], None] | None = None
) -> server.LocalRuntimeContext:
    bootstrap = SimpleNamespace(close=lambda: calls.append("close"))
    return server.LocalRuntimeContext(
        config=cast(Any, None),
        entrypoint=cast(Any, None),
        config_path=tmp_path / "runtime.yaml",
        pipeline=cast(Any, SimpleNamespace(bootstrap=bootstrap)),
        trading_controller=None,
        runner=cast(Any, None),
        auto_trader=SimpleNamespace(
            configure_controller_runner=lambda runner: None,
            start=start or (lambda: calls.append("start")),
            stop=lambda: calls.append("stop"),
        ),
        secret_manager=cast(Any, None),
    )


def test_stop_allows_restart_and_close_releases_bootstrap_once(tmp_path: Path) -> None:
    calls: list[str] = []
    context = _make_context(tmp_path, calls)
    context.start(auto_confirm=False)
    context.stop()
    context.start(auto_confirm=False)
    context.close()
    context.close()

    assert calls == ["start", "stop", "start", "stop", "close"]
    with pytest.raises(RuntimeError, match="został zamknięty"):
        context.start(auto_confirm=False)


def test_context_manager_releases_bootstrap_when_start_fails(tmp_path: Path) -> None:
    calls: list[str] = []

    def fail_start() -> None:
        raise RuntimeError("start failed")

    context = _make_context(tmp_path, calls, start=fail_start)
    with pytest.raises(RuntimeError, match="start failed"), context:
        pytest.fail("context published after failed start")
    assert calls == ["stop", "close"]


@pytest.mark.parametrize(
    "stop_at", ["export", "publish", "fallback", "publisher", "configure", "trader", None]
)
def test_cancelled_start_never_confirms_trading(tmp_path, stop_at):
    calls = []
    context = _make_context(tmp_path, calls)
    gate = server.StartupGate()
    context.bind_start_cancellation(gate)

    def visit(step):
        calls.append(step)
        if step == stop_at:
            gate.cancel()

    def append(state, *, metadata):
        assert metadata == {"source": "fallback"}
        assert state.portfolio_value == 0 and state.HasField("generated_at")
        visit("fallback")

    context.prometheus_exporter = SimpleNamespace(start=lambda: visit("export"))
    context.risk_publisher = SimpleNamespace(
        publish_once=lambda: visit("publish"), start=lambda: visit("publisher")
    )
    context.risk_store = SimpleNamespace(append=append)
    context.auto_trader = SimpleNamespace(
        configure_controller_runner=lambda runner: visit("configure"),
        start=lambda: visit("trader"),
        confirm_auto_trade=lambda enabled: visit("confirm" if enabled else "disable"),
    )
    context.start()
    sequence = ["export", "publish", "fallback", "publisher", "configure", "trader", "confirm"]
    assert calls == (sequence if stop_at is None else sequence[: sequence.index(stop_at) + 1])


@pytest.mark.parametrize("failure", ["publish_once", "start", "configure_controller_runner", None])
def test_startup_cancellation_is_not_an_ordinary_publisher_error(tmp_path, failure):
    from unittest.mock import Mock

    context = _make_context(tmp_path, [])
    context.risk_publisher = Mock()
    context.risk_publisher.publish_once.return_value = (object(),)
    context.risk_store = Mock()
    context.auto_trader = Mock()
    if failure:
        owner = (
            context.auto_trader
            if failure == "configure_controller_runner"
            else context.risk_publisher
        )
        getattr(owner, failure).side_effect = server.StartupCancelled
    context.start()
    context.risk_store.append.assert_not_called()
    if failure:
        context.auto_trader.start.assert_not_called()
        context.auto_trader.confirm_auto_trade.assert_not_called()
    else:
        context.auto_trader.confirm_auto_trade.assert_called_once_with(True)


def test_builder_transfers_ownership_and_exit_propagates(tmp_path, monkeypatch):
    calls = []
    context = _make_context(tmp_path, calls)
    context.auto_trader.confirm_auto_trade = lambda enabled: calls.append("confirm")

    def build(*, attempt, **kwargs):
        attempt.callback(calls.append, "rollback")
        return context

    monkeypatch.setattr(server, "_build_local_runtime_context", build)
    with pytest.raises(ValueError, match="body"), server.build_local_runtime_context() as owned:
        assert owned is context
        owned.start()
        assert calls == ["start", "confirm"]
        raise ValueError("body")
    assert calls == ["start", "confirm", "stop", "close"]
