"""Testy wymuszające moduł AI Signals dla komponentów bot_core.ai."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Iterator, Mapping, NoReturn, Sequence

import pytest

from bot_core.ai import AIManager, FilesystemModelRepository, ModelRepository
from bot_core.ai.feature_engineering import FeatureDataset, FeatureVector
from bot_core.ai.inference import DecisionModelInference
from bot_core.ai.pipeline import register_model_artifact
from bot_core.ai.scheduler import RetrainingScheduler, ScheduledTrainingJob, TrainingScheduler
from bot_core.ai.training import (
    ExternalModelAdapter,
    ExternalTrainingResult,
    ModelTrainer,
    register_external_model_adapter,
)
from bot_core.config.models import DecisionEngineConfig, DecisionOrchestratorThresholds
from bot_core.decision.orchestrator import DecisionOrchestrator
from bot_core.runtime.ai_retrain import LocalRetrainScheduler
from bot_core.security.capabilities import LicenseCapabilities, build_capabilities_from_payload
from bot_core.security.guards import (
    CapabilityGuard,
    LicenseCapabilityError,
    install_capability_guard,
    reset_capability_guard,
)


@pytest.fixture(autouse=True)
def _reset_guard() -> Iterator[None]:
    reset_capability_guard()
    yield
    reset_capability_guard()


def _capabilities(ai_enabled: bool) -> LicenseCapabilities:
    payload = {
        "edition": "pro",
        "environments": ["demo", "paper", "live"],
        "exchanges": {"binance_spot": True},
        "strategies": {"trend_d1": True},
        "runtime": {"multi_strategy_scheduler": True},
        "modules": {"ai_signals": ai_enabled},
        "limits": {},
    }
    return build_capabilities_from_payload(payload, effective_date=date(2025, 1, 1))


def _install_capabilities(ai_enabled: bool) -> None:
    install_capability_guard(_capabilities(ai_enabled))


def _training_dataset() -> FeatureDataset:
    return FeatureDataset(
        vectors=tuple(
            FeatureVector(
                timestamp=100 + idx,
                symbol="DEMO",
                features={"x": float(idx)},
                target_bps=float(idx),
            )
            for idx in range(6)
        ),
        metadata={},
    )


def test_ai_manager_requires_ai_module(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=False)
    with pytest.raises(LicenseCapabilityError):
        AIManager(model_dir=tmp_path)


def test_inference_requires_ai_module(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=False)
    repository = FilesystemModelRepository(tmp_path)
    with pytest.raises(LicenseCapabilityError):
        DecisionModelInference(repository)


def test_training_scheduler_requires_ai_module() -> None:
    _install_capabilities(ai_enabled=False)
    with pytest.raises(LicenseCapabilityError):
        TrainingScheduler()


def test_retraining_scheduler_requires_ai_module() -> None:
    _install_capabilities(ai_enabled=False)
    with pytest.raises(LicenseCapabilityError):
        RetrainingScheduler(interval=timedelta(hours=1))


def test_model_trainer_requires_ai_module() -> None:
    _install_capabilities(ai_enabled=False)
    with pytest.raises(LicenseCapabilityError):
        ModelTrainer()


def test_register_external_adapter_requires_ai_module() -> None:
    _install_capabilities(ai_enabled=False)

    def _unexpected_load(
        state: Mapping[str, object], features: Sequence[str], metadata: Mapping[str, object]
    ) -> NoReturn:
        raise AssertionError("adapter load should not be called while registering")

    adapter = ExternalModelAdapter(
        backend="xgboost",
        train=lambda _ctx: ExternalTrainingResult(state={}),
        load=_unexpected_load,
    )

    with pytest.raises(LicenseCapabilityError):
        register_external_model_adapter(adapter)


def test_ai_components_allowed_when_module_enabled(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=True)

    manager = AIManager(model_dir=tmp_path)
    repository = FilesystemModelRepository(tmp_path)
    DecisionModelInference(repository)
    scheduler = TrainingScheduler()
    job = ScheduledTrainingJob(
        name="test",
        scheduler=RetrainingScheduler(interval=timedelta(hours=1)),
        trainer_factory=lambda: ModelTrainer(),
        dataset_provider=lambda: pytest.skip("dataset provider nie powinien zostać wywołany"),
    )
    scheduler.register(job)


def test_ai_manager_keeps_lazy_training_bound_to_its_guard(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=True)
    manager = AIManager(model_dir=tmp_path)
    schedule = RetrainingScheduler(
        interval=timedelta(hours=1), persistence_path=tmp_path / "retrain.json"
    )
    _install_capabilities(ai_enabled=False)

    manager.register_training_job("bound", schedule, _training_dataset, symbol="DEMO")
    trained = manager.run_due_training_jobs()
    assert len(trained) == 1
    assert trained[0][2] is not None and trained[0][2].is_file()


def test_bound_orchestrator_uses_its_guard_when_registering_artifacts(tmp_path: Path) -> None:
    allowed = CapabilityGuard(_capabilities(ai_enabled=True))
    denied = CapabilityGuard(_capabilities(ai_enabled=False))
    config = DecisionEngineConfig(
        orchestrator=DecisionOrchestratorThresholds(
            max_cost_bps=10,
            min_net_edge_bps=1,
            max_daily_loss_pct=0.1,
            max_drawdown_pct=0.2,
            max_position_ratio=0.3,
            max_open_positions=5,
        )
    )
    permitted = DecisionOrchestrator(config, capability_guard=allowed)
    restricted = DecisionOrchestrator(config, capability_guard=denied)
    _install_capabilities(ai_enabled=False)

    artifact = ModelTrainer(backend="linear", capability_guard=allowed).train(_training_dataset())
    path = FilesystemModelRepository(tmp_path).save_model(artifact, filename="bound.json")
    inference = register_model_artifact(permitted, path, name="bound")
    assert inference.is_ready

    _install_capabilities(ai_enabled=True)
    with pytest.raises(LicenseCapabilityError, match="AI Signals"):
        restricted.load_repository_inference(
            FilesystemModelRepository(tmp_path), model_name="bound"
        )
    with pytest.raises(LicenseCapabilityError, match="AI Signals"):
        restricted.attach_named_inference("bound", inference)


def test_retrain_configuration_uses_bound_policy_before_loading_manifest(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=True)
    denied = CapabilityGuard(_capabilities(ai_enabled=False))
    with pytest.raises(LicenseCapabilityError, match="AI Signals"):
        LocalRetrainScheduler.build(
            cron_expression="0 3 * * *",
            manifest_path=tmp_path / "missing.yml",
            output_dir=tmp_path / "out",
            ai_manager=None,
            journal=None,
            capability_guard=denied,
        )


def test_oem_ai_scope_does_not_read_standalone_guard(tmp_path: Path) -> None:
    _install_capabilities(ai_enabled=False)
    assert AIManager(model_dir=tmp_path, capability_guard=None).list_training_jobs() == ()
