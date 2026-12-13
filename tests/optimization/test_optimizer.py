from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from bot_core.optimization import OptimizationScheduler, OptimizationTaskQueue, StrategyOptimizer
from bot_core.config.models import (
    RuntimeOptimizationSettings,
    StrategyDefinitionConfig,
    StrategyOptimizationSearchSpaceConfig,
    StrategyOptimizationTaskConfig,
)
from bot_core.strategies.base import MarketSnapshot, StrategyEngine, StrategySignal
from bot_core.strategies.catalog import (
    StrategyCatalog,
    StrategyDefinition,
    StrategyEngineSpec,
)
from bot_core.runtime.pipeline import _configure_optimization_scheduler
from bot_core.security.capabilities import build_capabilities_from_payload
from bot_core.security.guards import CapabilityGuard


class StubFeed:
    def load_history(self, strategy_name: str, bars: int) -> tuple[MarketSnapshot, ...]:
        snapshot = MarketSnapshot(
            symbol="TEST/USDT",
            timestamp=0,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=0.0,
        )
        return tuple(snapshot for _ in range(max(1, bars)))

    def fetch_latest(self, strategy_name: str) -> tuple[MarketSnapshot, ...]:
        return self.load_history(strategy_name, 1)


class StubRuntime:
    def __init__(self) -> None:
        self.data_feed = StubFeed()
        self.optimization_scheduler: OptimizationScheduler | None = None
        self.optimization_queue: OptimizationTaskQueue | None = None


class DummyEngine(StrategyEngine):
    def __init__(
        self, *, parameters: Mapping[str, object], metadata: Mapping[str, object] | None
    ) -> None:
        self.parameters = parameters
        self.metadata = metadata
        self.history: list[MarketSnapshot] = []

    def warm_up(self, history: Sequence[MarketSnapshot]) -> None:
        self.history = list(history)

    def on_data(self, snapshot: MarketSnapshot) -> tuple[StrategySignal, ...]:
        alpha = self.parameters.get("alpha", 0.0)
        assert isinstance(alpha, (int, float))
        confidence = float(alpha)
        return (StrategySignal(symbol=snapshot.symbol, side="BUY", confidence=confidence),)


def _build_catalog() -> tuple[StrategyCatalog, StrategyDefinition]:
    catalog = StrategyCatalog()

    def _factory(
        *, name: str, parameters: Mapping[str, object], metadata: Mapping[str, object] | None = None
    ) -> StrategyEngine:
        return DummyEngine(parameters=parameters, metadata=metadata)

    spec = StrategyEngineSpec(
        key="dummy",
        factory=_factory,
        license_tier="basic",
        risk_classes=("a",),
        required_data=("ohlcv",),
    )
    catalog.register(spec)
    definition = StrategyDefinition(
        name="alpha",
        engine="dummy",
        license_tier="basic",
        risk_classes=("a",),
        required_data=("ohlcv",),
        parameters={"alpha": 0.0},
    )
    return catalog, definition


def test_grid_search_returns_best_candidate() -> None:
    catalog, definition = _build_catalog()
    optimizer = StrategyOptimizer(catalog)

    def evaluator(engine: StrategyEngine, params: dict[str, float]):
        score = -abs(params["alpha"] - 2.0)
        return score, {"alpha": params["alpha"]}

    report = optimizer.optimize(
        base_definition=definition,
        algorithm="grid",
        objective="utility",
        goal="maximize",
        search_grid={"alpha": [0.0, 1.0, 2.0, 3.0]},
        search_bounds={},
        max_trials=10,
        evaluator=evaluator,
    )

    assert report.best.parameters["alpha"] == 2.0
    assert len(report.trials) >= 4


def test_optimizer_uses_context_policy_for_each_trial(monkeypatch):
    catalog, definition = _build_catalog()
    catalog.register(replace(catalog.get("dummy"), capability="fixture_strategy"))
    permit = CapabilityGuard(
        build_capabilities_from_payload(
            {"strategies": {"fixture_strategy": True}}, effective_date=date.today()
        )
    )
    deny = CapabilityGuard(build_capabilities_from_payload({}, effective_date=date.today()))
    monkeypatch.setattr("bot_core.security.guards._GLOBAL_GUARD", deny)
    optimizer = StrategyOptimizer(catalog, capability_guard=permit)
    report = optimizer.optimize(
        base_definition=definition,
        algorithm="grid",
        objective="utility",
        goal="maximize",
        search_grid={"alpha": [1.0, 2.0]},
        search_bounds={},
        max_trials=2,
        evaluator=lambda _, parameters: parameters["alpha"],
    )
    assert [trial.score for trial in report.trials] == [1.0, 2.0]


def test_bayesian_optimizer_improves_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bot_core.optimization.optimizer.optuna", None)
    catalog, definition = _build_catalog()
    optimizer = StrategyOptimizer(catalog)

    def evaluator(engine: StrategyEngine, params: dict[str, float]):
        score = (params["alpha"] - 1.0) ** 2
        return score, {}

    report = optimizer.optimize(
        base_definition=definition,
        algorithm="bayesian",
        objective="mse",
        goal="minimize",
        search_grid={},
        search_bounds={"alpha": (0.0, 4.0, None)},
        max_trials=15,
        evaluator=evaluator,
        random_seed=42,
    )

    assert abs(report.best.parameters["alpha"] - 1.0) < 0.6


def test_bayesian_optimizer_uses_public_trial_api(monkeypatch: pytest.MonkeyPatch) -> None:
    suggestions: list[tuple[str, object]] = []
    trial_values = iter((1.5, 2.0))

    class Trial:
        def suggest_float(
            self, name: str, low: float, high: float, *, step: float | None = None
        ) -> float:
            suggestions.append((name, (low, high, step)))
            return next(trial_values)

        def suggest_categorical(self, name: str, choices: Sequence[object]) -> object:
            suggestions.append((name, tuple(choices)))
            return choices[0]

    def create_study(*, direction: str) -> SimpleNamespace:
        assert direction == "maximize"
        return SimpleNamespace(ask=Trial)

    monkeypatch.setattr(
        "bot_core.optimization.optimizer.optuna", SimpleNamespace(create_study=create_study)
    )
    catalog, definition = _build_catalog()
    report = StrategyOptimizer(catalog).optimize(
        base_definition=definition,
        algorithm="bayesian",
        objective="utility",
        goal="maximize",
        search_grid={"mode": ("one", "two")},
        search_bounds={"alpha": (0.0, 4.0, 0.5)},
        max_trials=2,
        evaluator=lambda _, parameters: parameters["alpha"],
    )

    assert suggestions == [("alpha", (0.0, 4.0, 0.5)), ("mode", ("one", "two"))] * 2
    assert report.best.parameters["alpha"] == 2.0
    assert report.best.parameters["mode"] == "one"


def test_scheduler_runs_task_and_exports_reports(tmp_path: Path) -> None:
    catalog, definition = _build_catalog()
    optimizer = StrategyOptimizer(catalog)

    def evaluator(engine: StrategyEngine, params: dict[str, float]):
        score = -abs(params["alpha"] - 3.0)
        return score, {}

    search_space = StrategyOptimizationSearchSpaceConfig(grid={"alpha": [1.0, 2.0, 3.0]})
    task_config = StrategyOptimizationTaskConfig(
        name="alpha-task",
        strategy="alpha",
        algorithm="grid",
        max_trials=3,
        search_space=search_space,
    )

    scheduler = OptimizationScheduler(optimizer, report_directory=tmp_path)
    scheduler.add_task(
        config=task_config,
        definition=definition,
        evaluator=evaluator,
        default_algorithm="grid",
    )

    reports = scheduler.trigger()
    scheduler.stop()

    assert reports
    assert reports[0].best.parameters["alpha"] == 3.0
    exported = list(tmp_path.glob("*.html"))
    assert exported, "brak wyeksportowanego raportu HTML"


def test_pipeline_configures_optimization_scheduler(tmp_path: Path) -> None:
    catalog, definition = _build_catalog()
    strategy_config = StrategyDefinitionConfig(
        name="alpha",
        engine="dummy",
        parameters={"alpha": 0.0},
        license_tier="basic",
        risk_classes=("a",),
        required_data=(),
    )
    core_config = type("CoreStub", (), {"strategy_definitions": {"alpha": strategy_config}})()
    optimization_cfg = RuntimeOptimizationSettings(
        enabled=True,
        default_algorithm="grid",
        report_directory=tmp_path,
        tasks=(
            StrategyOptimizationTaskConfig(
                name="alpha-task",
                strategy="alpha",
                algorithm="grid",
                max_trials=3,
                search_space=StrategyOptimizationSearchSpaceConfig(grid={"alpha": [0.0, 1.0]}),
            ),
        ),
    )

    runtime = StubRuntime()
    scheduler = _configure_optimization_scheduler(
        runtime,
        core_config=core_config,
        optimization_cfg=optimization_cfg,
        catalog=catalog,
    )

    assert scheduler is not None
    assert runtime.optimization_scheduler is scheduler
    reports = scheduler.trigger()
    scheduler.stop()
    assert reports


def test_scheduler_uses_queue_and_quality_baseline(tmp_path: Path) -> None:
    catalog, definition = _build_catalog()
    strategy_config = StrategyDefinitionConfig(
        name="alpha",
        engine="dummy",
        parameters={"alpha": 0.0},
        license_tier="basic",
        risk_classes=("a",),
        required_data=(),
    )
    core_config = type("CoreStub", (), {"strategy_definitions": {"alpha": strategy_config}})()
    optimization_cfg = RuntimeOptimizationSettings(
        enabled=True,
        default_algorithm="grid",
        report_directory=tmp_path,
        tasks=(
            StrategyOptimizationTaskConfig(
                name="alpha-task",
                strategy="alpha",
                algorithm="grid",
                max_trials=2,
                search_space=StrategyOptimizationSearchSpaceConfig(grid={"alpha": [0.0, 1.0]}),
            ),
        ),
    )

    class StubRepo:
        def get_quality_report(
            self, version: str
        ) -> dict[str, str | float]:  # pragma: no cover - prosty stub
            return {"version": version, "score": 0.42}

    runtime = StubRuntime()
    scheduler = _configure_optimization_scheduler(
        runtime,
        core_config=core_config,
        optimization_cfg=optimization_cfg,
        model_repository=StubRepo(),
        catalog=catalog,
    )

    assert scheduler is not None
    assert runtime.optimization_scheduler is scheduler
    reports = scheduler.trigger()
    scheduler.stop()
    assert runtime.optimization_queue is not None
    runtime.optimization_queue.shutdown()
    assert reports
    assert reports[0].best.metadata.get("baseline_quality", {}).get("score") == 0.42
