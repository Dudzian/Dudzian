"""Runtime telemetry must not start when configured authentication cannot load."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from bot_core.config.loader import load_core_config
import bot_core.runtime.bootstrap as bootstrap
from tests.test_runtime_bootstrap import (
    _disable_exchange_health,
    _prepare_manager,
    _write_config_custom,
)


@pytest.mark.parametrize("service", ["metrics", "risk"])
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param("invalid", id="scalar"),
        pytest.param("", id="empty-string"),
        pytest.param(0, id="zero"),
        pytest.param([None], id="null-entry"),
        pytest.param(
            [{"token_id": "valid", "token_value": "synthetic-only"}, []], id="mixed-entries"
        ),
        pytest.param([{"token_id": True, "token_value": "synthetic-only"}], id="identifier-type"),
        pytest.param([{"token_id": "fixture", "token_value": ["invalid"]}], id="credential-type"),
        pytest.param(
            [{"token_id": "fixture", "token_value": "synthetic-only", "scopes": [None]}],
            id="scope-type",
        ),
        pytest.param(
            [{"token_id": "fixture", "token_value": "synthetic-only", "scopes": " "}],
            id="blank-scope",
        ),
        pytest.param(
            [{"token_id": "fixture", "token_value": "synthetic-only", "scope": ["fixture.read"]}],
            id="unknown-scope-field",
        ),
    ],
)
def test_bootstrap_rejects_malformed_explicit_rbac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: str, tokens: object
) -> None:
    security_config = {"enabled": True, "rbac_tokens": tokens}
    config_path = _write_config_custom(
        tmp_path,
        runtime_metrics=security_config if service == "metrics" else {"enabled": False},
        runtime_risk_service=security_config if service == "risk" else {"enabled": False},
    )
    _, manager = _prepare_manager()
    _disable_exchange_health(monkeypatch)
    constructed = []

    def record_factory(*args, **kwargs):
        constructed.append(True)
        return None

    monkeypatch.setattr(bootstrap, f"build_{service}_server_from_config", record_factory)

    with pytest.raises(ValueError, match=rf"runtime\.{service}_service\.rbac_tokens"):
        bootstrap.bootstrap_environment(
            "binance_paper", config_path=config_path, secret_manager=manager
        )

    assert constructed == []


@pytest.mark.parametrize("service", ["metrics", "risk"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"rbac_tokens": None}, id="null"),
        pytest.param({"rbac_tokens": False}, id="false"),
        pytest.param({"rbac_tokens": []}, id="empty-list"),
    ],
)
def test_optional_rbac_can_remain_disabled(
    tmp_path: Path, service: str, options: dict[str, object]
) -> None:
    security_config = {"enabled": True, **options}
    config_path = _write_config_custom(
        tmp_path,
        runtime_metrics=security_config if service == "metrics" else {"enabled": False},
        runtime_risk_service=security_config if service == "risk" else {"enabled": False},
    )

    config = load_core_config(config_path)

    assert getattr(config, f"{service}_service").rbac_tokens == ()


@pytest.mark.parametrize("service", ["metrics", "risk"])
def test_configured_rbac_failure_prevents_service_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, service: str
) -> None:
    security_config = {
        "enabled": True,
        "rbac_tokens": [
            {
                "token_id": "fixture-token",
                "token_value": "synthetic-only",
                "scopes": [f"{service}.read"],
            }
        ],
    }
    config_path = _write_config_custom(
        tmp_path,
        runtime_metrics=security_config if service == "metrics" else {"enabled": False},
        runtime_risk_service=security_config if service == "risk" else {"enabled": False},
    )
    _, manager = _prepare_manager()
    _disable_exchange_health(monkeypatch)
    constructed = []

    def fail_validator(*args, **kwargs):
        raise RuntimeError("Synthetic authentication dependency failure")

    def build_server(*args, **kwargs):
        constructed.append(kwargs)
        return None

    monkeypatch.setattr(bootstrap, "build_service_token_validator", fail_validator)
    monkeypatch.setattr(bootstrap, f"build_{service}_server_from_config", build_server)

    context = bootstrap.bootstrap_environment(
        "binance_paper", config_path=config_path, secret_manager=manager
    )

    assert constructed == []
    assert getattr(context, f"{service}_server") is None
    assert getattr(context, f"{service}_service_enabled") is False
    assert "Nie udało się zbudować walidatora RBAC" in caplog.text


@pytest.mark.parametrize("service", ["metrics", "risk"])
@pytest.mark.parametrize("mapping_form", [False, True], ids=["list", "mapping-with-aliases"])
def test_valid_configured_rbac_reaches_service_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: str, mapping_form: bool
) -> None:
    token_config: object = (
        {"id": "fixture-token", "value": "synthetic-only", "scopes": f"{service}.read"}
        if mapping_form
        else [
            {
                "token_id": "fixture-token",
                "token_value": "synthetic-only",
                "scopes": [f"{service}.read"],
            }
        ]
    )
    security_config = {"enabled": True, "rbac_tokens": token_config}
    config_path = _write_config_custom(
        tmp_path,
        runtime_metrics=security_config if service == "metrics" else {"enabled": False},
        runtime_risk_service=security_config if service == "risk" else {"enabled": False},
    )
    _, manager = _prepare_manager()
    _disable_exchange_health(monkeypatch)
    constructed = []

    def build_server(*args, **kwargs):
        constructed.append(kwargs)
        return None

    monkeypatch.setattr(bootstrap, f"build_{service}_server_from_config", build_server)

    bootstrap.bootstrap_environment(
        "binance_paper", config_path=config_path, secret_manager=manager
    )

    assert len(constructed) == 1
    validator = constructed[0]["token_validator"]
    assert validator.validate("synthetic-only", scope=f"{service}.read") is not None
    assert validator.validate("synthetic-only", scope=f"{service}.write") is None
    assert validator.validate("invalid-fixture", scope=f"{service}.read") is None


@pytest.mark.parametrize("service", ["metrics", "risk"])
def test_factory_typeerror_cannot_retry_without_configured_rbac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, service: str
) -> None:
    security_config = {
        "enabled": True,
        "rbac_tokens": [
            {
                "token_id": "fixture-token",
                "token_value": "synthetic-only",
                "scopes": [f"{service}.read"],
            }
        ],
    }
    config_path = _write_config_custom(
        tmp_path,
        runtime_metrics=security_config if service == "metrics" else {"enabled": False},
        runtime_risk_service=security_config if service == "risk" else {"enabled": False},
    )
    _, manager = _prepare_manager()
    _disable_exchange_health(monkeypatch)
    calls = []
    started = []

    def build_server(*args, **kwargs):
        calls.append(kwargs)
        if kwargs.get("token_validator") is not None:
            raise TypeError("Synthetic error inside configured authentication construction")
        return SimpleNamespace(
            start=lambda: started.append(True),
            address="synthetic-only",
            publish=lambda _: None,
            store=None,
        )

    monkeypatch.setattr(bootstrap, f"build_{service}_server_from_config", build_server)
    monkeypatch.setattr(
        bootstrap,
        "RiskSnapshotPublisher",
        lambda *args, **kwargs: SimpleNamespace(start=lambda: None),
    )

    context = bootstrap.bootstrap_environment(
        "binance_paper", config_path=config_path, secret_manager=manager
    )

    assert started == []
    assert len(calls) == 1
    assert getattr(context, f"{service}_server") is None
    expected_log = (
        "Nie udało się uruchomić MetricsService"
        if service == "metrics"
        else "Nie udało się zbudować konfiguracji RiskService"
    )
    assert expected_log in caplog.text
