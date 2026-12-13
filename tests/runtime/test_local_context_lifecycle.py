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
