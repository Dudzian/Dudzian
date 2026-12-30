"""Procedury rozruchowe spinające konfigurację z modułami runtime."""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import logging
import os
import stat
import unicodedata
from urllib.parse import urlparse
import sys
import hashlib
from contextlib import ExitStack, contextmanager
from collections.abc import Collection, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import EllipsisType, ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Never, Protocol, SupportsFloat, SupportsIndex

from bot_core.alerts import AlertSeverity, DefaultAlertRouter, emit_alert
from bot_core.alerts.base import AlertAuditLog, AlertChannel
from bot_core.config.loader import load_core_config
from bot_core.config.models import (
    CoreConfig,
    DecisionJournalConfig,
    EnvironmentAIConfig,
    EnvironmentAIEnsembleConfig,
    EnvironmentAIModelConfig,
    EnvironmentAIPipelineScheduleConfig,
    EnvironmentConfig,
    LicenseValidationConfig,
    LiveChecklistDocumentConfig,
    LiveReadinessChecklistConfig,
    RiskProfileConfig,
)
from bot_core.config.validation import assert_core_config_valid
from bot_core.exchanges.base import (
    Environment,
    ExchangeAdapter,
    ExchangeAdapterFactory,
    ExchangeCredentials,
)
from bot_core.exchanges.factory import ExchangeAdapterConfig, build_exchange_adapter
from bot_core.exchanges.binance import BinanceFuturesAdapter, BinanceSpotAdapter
from bot_core.exchanges.bitfinex import BitfinexSpotAdapter
from bot_core.exchanges.bitmex import BitmexFuturesAdapter
from bot_core.exchanges.bybit import BybitFuturesAdapter, BybitMarginAdapter, BybitSpotAdapter
from bot_core.exchanges.coinbase import (
    CoinbaseFuturesAdapter,
    CoinbaseMarginAdapter,
    CoinbaseSpotAdapter,
)
from bot_core.exchanges.kraken import KrakenFuturesAdapter, KrakenSpotAdapter


def _is_expected_missing_dependency(
    exc: ModuleNotFoundError, *, allowed_prefixes: tuple[str, ...]
) -> bool:
    missing = getattr(exc, "name", None)
    if not missing:
        return False
    return any(missing == prefix or missing.startswith(f"{prefix}.") for prefix in allowed_prefixes)


def _raise_optional_dependency_unavailable(
    symbol: str,
    *,
    dependency_chain: str,
    cause: BaseException | None = None,
) -> Never:
    message = (
        f"Niedostępny symbol optional dependency: {symbol}. Wymagany chain: {dependency_chain}."
    )
    if cause is not None:
        raise RuntimeError(message) from cause
    raise RuntimeError(message)


def _make_unavailable_class(
    symbol: str,
    *,
    dependency_chain: str,
    cause: BaseException,
) -> type:
    class _Unavailable:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _raise_optional_dependency_unavailable(
                symbol,
                dependency_chain=dependency_chain,
                cause=cause,
            )

    _Unavailable.__name__ = symbol
    _Unavailable.__qualname__ = symbol
    return _Unavailable


def _make_unavailable_error(symbol: str) -> type[Exception]:
    class _UnavailableError(Exception):
        pass

    _UnavailableError.__name__ = symbol
    _UnavailableError.__qualname__ = symbol
    return _UnavailableError


class _UnavailableLicenseValidationError(Exception):
    result = None


_UnavailableLicenseValidationError.__name__ = "LicenseValidationError"
_UnavailableLicenseValidationError.__qualname__ = "LicenseValidationError"


def _make_unavailable_callable(
    symbol: str,
    *,
    dependency_chain: str,
    cause: BaseException,
) -> Callable[..., Any]:
    def _raiser(*_args: Any, **_kwargs: Any) -> Any:
        _raise_optional_dependency_unavailable(
            symbol,
            dependency_chain=dependency_chain,
            cause=cause,
        )

    return _raiser


class _OfflineLicenseServiceFactory(Protocol):
    def __call__(self, *, verify_key_hex: str) -> _SecurityLicenseService: ...


try:  # pragma: no cover - opcjonalny adapter z dodatkowymi zależnościami
    from bot_core.exchanges.nowa_gielda import NowaGieldaSpotAdapter
except ModuleNotFoundError as exc:  # pragma: no cover - brak opcjonalnych zależności adaptera
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.exchanges.nowa_gielda", "httpx"),
    ):
        raise
    _NOWA_GIELDA_IMPORT_ERROR = exc

    NowaGieldaSpotAdapter = _make_unavailable_class(  # type: ignore[assignment]
        "NowaGieldaSpotAdapter",
        dependency_chain="bot_core.exchanges.nowa_gielda -> httpx",
        cause=_NOWA_GIELDA_IMPORT_ERROR,
    )
from bot_core.exchanges.deribit import DeribitFuturesAdapter
from bot_core.exchanges.kucoin import KuCoinSpotAdapter
from bot_core.exchanges.okx import OKXFuturesAdapter, OKXMarginAdapter, OKXSpotAdapter

try:  # pragma: no cover - loopback może wymagać opcjonalnego klienta HTTP
    from bot_core.exchanges.testing.loopback import LoopbackExchangeAdapter
except ModuleNotFoundError as exc:  # pragma: no cover
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.exchanges.testing.loopback", "httpx"),
    ):
        raise
    _LOOPBACK_IMPORT_ERROR = exc

    LoopbackExchangeAdapter = _make_unavailable_class(  # type: ignore[assignment]
        "LoopbackExchangeAdapter",
        dependency_chain="bot_core.exchanges.testing.loopback -> httpx",
        cause=_LOOPBACK_IMPORT_ERROR,
    )
from bot_core.exchanges.health import HealthCheckResult, HealthMonitor, HealthStatus
from bot_core.exchanges.health_checks import build_standard_health_checks
from bot_core.exchanges.zonda import ZondaSpotAdapter

try:  # pragma: no cover - moduły risk mogą zależeć od opcjonalnych komponentów security
    from bot_core.risk.base import RiskRepository
    from bot_core.risk.engine import ThresholdRiskEngine
    from bot_core.risk.settings import RiskManagerSettings, derive_risk_manager_settings
    from bot_core.risk.factory import build_risk_profile_from_config
    from bot_core.risk.repository import FileRiskRepository
except ModuleNotFoundError as exc:  # pragma: no cover
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.risk", "bot_core.security", "cryptography"),
    ):
        raise
    _RISK_IMPORT_ERROR = exc
    RiskRepository = Any  # type: ignore[misc,assignment]
    RiskManagerSettings = Any  # type: ignore[misc,assignment]

    ThresholdRiskEngine = _make_unavailable_class(  # type: ignore[assignment]
        "ThresholdRiskEngine",
        dependency_chain="bot_core.risk -> bot_core.security",
        cause=_RISK_IMPORT_ERROR,
    )

    derive_risk_manager_settings = _make_unavailable_callable(  # type: ignore[assignment]
        "derive_risk_manager_settings",
        dependency_chain="bot_core.risk.settings -> bot_core.security",
        cause=_RISK_IMPORT_ERROR,
    )

    build_risk_profile_from_config = _make_unavailable_callable(  # type: ignore[assignment]
        "build_risk_profile_from_config",
        dependency_chain="bot_core.risk.factory -> bot_core.security",
        cause=_RISK_IMPORT_ERROR,
    )

    FileRiskRepository = _make_unavailable_class(  # type: ignore[assignment]
        "FileRiskRepository",
        dependency_chain="bot_core.risk.repository -> bot_core.security",
        cause=_RISK_IMPORT_ERROR,
    )

try:  # pragma: no cover - risk events mogą być niedostępne bez modułów security
    from bot_core.risk.events import RiskDecisionLog
except ModuleNotFoundError as exc:  # pragma: no cover
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.risk.events", "bot_core.security", "cryptography"),
    ):
        raise
    _RISK_EVENTS_IMPORT_ERROR = exc

    RiskDecisionLog = _make_unavailable_class(  # type: ignore[assignment]
        "RiskDecisionLog",
        dependency_chain="bot_core.risk.events -> bot_core.security.signing",
        cause=_RISK_EVENTS_IMPORT_ERROR,
    )

try:  # pragma: no cover - security stack opcjonalny w odchudzonych buildach
    from bot_core.security.signing import verify_hmac_signature
    from bot_core.security import (
        SecretManager,
        SecretStorageError as _SecuritySecretStorageError,
        build_service_token_validator,
    )
    from bot_core.security.fingerprint import (
        DeviceFingerprintGenerator as _SecurityDeviceFingerprintGenerator,
        FingerprintError as _SecurityFingerprintError,
    )
    from bot_core.security.fingerprint_lock import (
        FingerprintLockError as _SecurityFingerprintLockError,
        load_fingerprint_lock,
        verify_local_hardware,
    )
    from bot_core.security.license import (
        LicenseValidationError as _SecurityLicenseValidationError,
        LicenseValidationResult,
        validate_license_from_config,
    )
    from bot_core.security.messages import make_warning
    from bot_core.security.license_service import (
        LicenseService as _SecurityLicenseService,
        LicenseServiceError as _SecurityLicenseServiceError,
    )
    from bot_core.security.guards import (
        LicenseCapabilityError as _SecurityLicenseCapabilityError,
        build_capability_guard,
        get_capability_guard,
    )
    from bot_core.security.runtime_integrity import (
        RuntimeIntegrityError as _SecurityRuntimeIntegrityError,
        verify_bundle_integrity,
    )
    from bot_core.security.tokens import ServiceTokenValidator
except ModuleNotFoundError as exc:  # pragma: no cover - fallback import-time dla optional deps
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.security", "cryptography", "keyring"),
    ):
        raise
    _SECURITY_IMPORT_ERROR = exc
    SecretManager = Any  # type: ignore[misc,assignment]
    ServiceTokenValidator = Any  # type: ignore[misc,assignment]
    LicenseValidationResult = Any  # type: ignore[misc,assignment]

    SecretStorageError = _make_unavailable_error("SecretStorageError")
    FingerprintError = _make_unavailable_error("FingerprintError")
    FingerprintLockError = _make_unavailable_error("FingerprintLockError")
    LicenseValidationError: (
        type[_SecurityLicenseValidationError] | type[_UnavailableLicenseValidationError]
    ) = _UnavailableLicenseValidationError
    LicenseServiceError = _make_unavailable_error("LicenseServiceError")

    class _UnavailableLicenseCapabilityError(Exception):
        def __init__(self, *args: object, capability: str | None = None) -> None:
            super().__init__(*args)
            self.capability = capability

    _UnavailableLicenseCapabilityError.__name__ = "LicenseCapabilityError"
    _UnavailableLicenseCapabilityError.__qualname__ = "LicenseCapabilityError"
    LicenseCapabilityError: (
        type[_SecurityLicenseCapabilityError] | type[_UnavailableLicenseCapabilityError]
    ) = _UnavailableLicenseCapabilityError

    RuntimeIntegrityError = _make_unavailable_error("RuntimeIntegrityError")

    DeviceFingerprintGenerator: type[_SecurityDeviceFingerprintGenerator] = _make_unavailable_class(
        "DeviceFingerprintGenerator",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )

    class _UnavailableLicenseService:
        def __init__(self, *_args: object, **_kwargs: object) -> Never:
            _raise_optional_dependency_unavailable(
                "LicenseService",
                dependency_chain="bot_core.security",
                cause=_SECURITY_IMPORT_ERROR,
            )

    _UnavailableLicenseService.__name__ = "LicenseService"
    _UnavailableLicenseService.__qualname__ = "LicenseService"
    LicenseService: _OfflineLicenseServiceFactory = _UnavailableLicenseService

    def verify_bundle_integrity() -> None:
        return None

    def get_capability_guard() -> CapabilityGuard | None:
        return None

    def make_warning(*args: Any, **kwargs: Any) -> str:
        message = kwargs.get("message")
        if isinstance(message, str) and message:
            return message
        if args:
            return str(args[0])
        return "security_unavailable"

    verify_hmac_signature = _make_unavailable_callable(  # type: ignore[assignment]
        "verify_hmac_signature",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
    build_service_token_validator = _make_unavailable_callable(  # type: ignore[assignment]
        "build_service_token_validator",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
    load_fingerprint_lock = _make_unavailable_callable(  # type: ignore[assignment]
        "load_fingerprint_lock",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
    verify_local_hardware = _make_unavailable_callable(  # type: ignore[assignment]
        "verify_local_hardware",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
    validate_license_from_config = _make_unavailable_callable(  # type: ignore[assignment]
        "validate_license_from_config",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
    build_capability_guard = _make_unavailable_callable(  # type: ignore[assignment]
        "build_capability_guard",
        dependency_chain="bot_core.security",
        cause=_SECURITY_IMPORT_ERROR,
    )
else:
    DeviceFingerprintGenerator = _SecurityDeviceFingerprintGenerator
    SecretStorageError = _SecuritySecretStorageError
    FingerprintError = _SecurityFingerprintError
    FingerprintLockError = _SecurityFingerprintLockError
    LicenseValidationError = _SecurityLicenseValidationError
    LicenseCapabilityError = _SecurityLicenseCapabilityError
    LicenseService = _SecurityLicenseService
    LicenseServiceError = _SecurityLicenseServiceError
    RuntimeIntegrityError = _SecurityRuntimeIntegrityError

try:  # pragma: no cover - TCO reporting może zależeć od opcjonalnych modułów security
    from bot_core.runtime.tco_reporting import RuntimeTCOReporter
except ModuleNotFoundError as exc:  # pragma: no cover
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=(
            "bot_core.runtime.tco_reporting",
            "bot_core.tco",
            "bot_core.security",
            "cryptography",
        ),
    ):
        raise
    _TCO_IMPORT_ERROR = exc

    RuntimeTCOReporter = _make_unavailable_class(  # type: ignore[assignment]
        "RuntimeTCOReporter",
        dependency_chain="bot_core.runtime.tco_reporting -> bot_core.tco -> bot_core.security",
        cause=_TCO_IMPORT_ERROR,
    )

try:  # pragma: no cover - ExecutionService może być niedostępny w niektórych dystrybucjach
    from bot_core.execution.base import ExecutionService as CoreExecutionService  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - brak modułu execution
    CoreExecutionService = None  # type: ignore

try:  # pragma: no cover - PaperTradingExecutionService zależy od modułów opcjonalnych
    from bot_core.execution.paper import (  # type: ignore[attr-defined]
        MarketMetadata as PaperMarketMetadata,
        PaperTradingExecutionService,
    )
except Exception:  # pragma: no cover - brak modułu paper execution
    PaperTradingExecutionService = None  # type: ignore
    PaperMarketMetadata = None  # type: ignore

if TYPE_CHECKING:  # pragma: no cover - tylko do typów
    from bot_core.runtime.metrics_alerts import UiTelemetryAlertOptions
    from bot_core.alerts import (
        DefaultAlertRouter,
        EmailChannel,
        MessengerChannel,
        SMSChannel,
        SignalChannel,
        TelegramChannel,
        WhatsAppChannel,
    )
    from bot_core.alerts.base import AlertAuditLog, AlertChannel
    from bot_core.alerts.channels.providers import SmsProviderConfig
    from bot_core.config.models import (
        CoreConfig,
        DecisionJournalConfig,
        EmailChannelSettings,
        EnvironmentConfig,
        MessengerChannelSettings,
        RiskProfileConfig,
        SMSProviderSettings,
        SignalChannelSettings,
        TelegramChannelSettings,
        WhatsAppChannelSettings,
        InstrumentUniverseConfig,
    )
    from bot_core.security.capabilities import LicenseCapabilities
    from bot_core.security.guards import CapabilityGuard
else:  # pragma: no cover - w runtime typy nie są wymagane
    if "DefaultAlertRouter" not in globals():
        DefaultAlertRouter = Any  # type: ignore[misc,assignment]
    if "AlertAuditLog" not in globals():
        AlertAuditLog = Any  # type: ignore[misc,assignment]
    if "AlertChannel" not in globals():
        AlertChannel = Any  # type: ignore[misc,assignment]
    if "EmailChannel" not in globals():
        EmailChannel = Any  # type: ignore[misc,assignment]
    if "SMSChannel" not in globals():
        SMSChannel = Any  # type: ignore[misc,assignment]
    if "TelegramChannel" not in globals():
        TelegramChannel = Any  # type: ignore[misc,assignment]
    if "SignalChannel" not in globals():
        SignalChannel = Any  # type: ignore[misc,assignment]
    if "WhatsAppChannel" not in globals():
        WhatsAppChannel = Any  # type: ignore[misc,assignment]
    if "MessengerChannel" not in globals():
        MessengerChannel = Any  # type: ignore[misc,assignment]
    if "SmsProviderConfig" not in globals():
        SmsProviderConfig = Any  # type: ignore[misc,assignment]
    if "CoreConfig" not in globals():
        CoreConfig = Any  # type: ignore[misc,assignment]
    if "DecisionJournalConfig" not in globals():
        DecisionJournalConfig = Any  # type: ignore[misc,assignment]
    if "EmailChannelSettings" not in globals():
        EmailChannelSettings = Any  # type: ignore[misc,assignment]
    if "EnvironmentConfig" not in globals():
        EnvironmentConfig = Any  # type: ignore[misc,assignment]
    if "MessengerChannelSettings" not in globals():
        MessengerChannelSettings = Any  # type: ignore[misc,assignment]
    if "RiskProfileConfig" not in globals():
        RiskProfileConfig = Any  # type: ignore[misc,assignment]
    if "SMSProviderSettings" not in globals():
        SMSProviderSettings = Any  # type: ignore[misc,assignment]
    if "SignalChannelSettings" not in globals():
        SignalChannelSettings = Any  # type: ignore[misc,assignment]
    if "TelegramChannelSettings" not in globals():
        TelegramChannelSettings = Any  # type: ignore[misc,assignment]
    if "WhatsAppChannelSettings" not in globals():
        WhatsAppChannelSettings = Any  # type: ignore[misc,assignment]
    if "LicenseCapabilities" not in globals():
        LicenseCapabilities = Any  # type: ignore[misc,assignment]
    if "CapabilityGuard" not in globals():
        CapabilityGuard = Any  # type: ignore[misc,assignment]

from bot_core.runtime.journal import (
    InMemoryTradingDecisionJournal,
    JsonlTradingDecisionJournal,
    TradingDecisionJournal,
)
from bot_core.runtime.file_metadata import (
    collect_security_warnings,
    file_reference_metadata,
    log_security_warnings,
)
from bot_core.runtime.live_signature_categories import (
    categorize_live_document,
    summarize_live_categories_from_documents,
)
from bot_core.runtime.paths import RuntimePaths, resolve_core_config_path
import bot_core.runtime.observability as _observability
from bot_core.runtime.observability import (
    RouterAlertSink,
    build_ui_alert_audit_metadata,
)
from bot_core.observability.metrics import get_global_metrics_registry

try:  # pragma: no cover - portfolio log może zależeć od opcjonalnego security stacku
    from bot_core.portfolio import PortfolioDecisionLog
except ModuleNotFoundError as exc:  # pragma: no cover
    if not _is_expected_missing_dependency(
        exc,
        allowed_prefixes=("bot_core.portfolio", "bot_core.security", "cryptography"),
    ):
        raise
    _PORTFOLIO_IMPORT_ERROR = exc

    PortfolioDecisionLog = _make_unavailable_class(  # type: ignore[assignment]
        "PortfolioDecisionLog",
        dependency_chain="bot_core.portfolio -> bot_core.security.signing",
        cause=_PORTFOLIO_IMPORT_ERROR,
    )

try:  # pragma: no cover - DecisionOrchestrator może być opcjonalny
    from bot_core.decision import DecisionOrchestrator  # type: ignore
except Exception:  # pragma: no cover
    DecisionOrchestrator = None  # type: ignore

try:  # pragma: no cover - integracja z AIManagerem jest opcjonalna
    from bot_core.ai.manager import AIManager as _AIManager
except Exception:  # pragma: no cover - środowiska bez modułu bot_core.ai.manager
    AIManager: type[object] | None = None
else:
    AIManager = _AIManager

# --- Rejestr komponentów alertowych ---------------------------------------------------


def _get_alert_components() -> Mapping[str, Any]:
    """Zwraca komponenty alertowe z modułu observability (proxy z warstwy bootstrap)."""
    components: object = _observability._get_alert_components()
    if not isinstance(components, Mapping):
        raise TypeError("Komponenty alertowe muszą być mapowaniem.")
    return components


def _clear_alert_component_cache() -> None:
    """Czyści cache komponentów alertów w module observability."""
    cache_clear = getattr(_observability._get_alert_components, "cache_clear", None)
    if callable(cache_clear):  # pragma: no cover - defensywnie
        cache_clear()


# Udostępniamy cache_clear dla testów oczekujących możliwości resetu cache.
_get_alert_components.cache_clear = _clear_alert_component_cache  # type: ignore[attr-defined]


def _allow_invalid_live_signatures() -> bool:
    value = os.getenv("BOT_CORE_ALLOW_INVALID_LIVE_SIGNATURES", "")
    return value.lower() in {"1", "true", "yes"}


def _is_test_mode() -> bool:
    return any(
        os.getenv(name) for name in ("PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS", "BOT_CORE_TEST_MODE")
    )


def _strip_diacritics(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _live_signature_error_is_missing_document(exc: Exception) -> bool:
    message = str(exc).lower()

    candidates = (
        "nie istnieje",
        "nie istnieje w ścieżce",
        "nie istnieje pod ścieżką",
        "nie znaleziono",
        "does not exist",
        "brak pliku",
        "file not found",
        "no such file",
        "no such file or directory",
    )
    normalized_candidates = tuple(_strip_diacritics(fragment) for fragment in candidates)
    normalized_message = _strip_diacritics(message)
    return any(
        fragment in message or normalized_fragment in normalized_message
        for fragment, normalized_fragment in zip(candidates, normalized_candidates)
    )


def _live_signature_error_is_configuration_error(exc: Exception) -> bool:
    message = str(exc).lower()

    fragments = (
        "sekcja live_readiness nie zawiera zadnych dokumentow do weryfikacji",
        "brak definicji dokumentu w live_readiness.documents",
        "zduplikowana definicja dokumentu w live_readiness.documents",
        "live_readiness section has no documents to verify",
        "missing document definition in live_readiness.documents",
        "duplicate document definition in live_readiness.documents",
    )
    normalized_message = _strip_diacritics(message)
    return any(_strip_diacritics(fragment) in normalized_message for fragment in fragments)


# --- Metrics service (opcjonalny – w niektórych gałęziach może nie istnieć) ---
try:  # pragma: no cover - środowiska bez grpcio lub wygenerowanych stubów
    from bot_core.runtime.metrics_service import (  # type: ignore
        MetricsServer,
        build_metrics_server_from_config,
    )
except Exception:  # pragma: no cover - brak zależności opcjonalnych
    MetricsServer = None  # type: ignore
    build_metrics_server_from_config = None  # type: ignore

try:  # pragma: no cover - risk service jest opcjonalny
    from bot_core.runtime.risk_service import (  # type: ignore
        RiskServer,
        RiskSnapshotBuilder,
        RiskSnapshotPublisher,
        build_risk_server_from_config,
    )
except Exception:  # pragma: no cover
    RiskServer = None  # type: ignore
    RiskSnapshotBuilder = None  # type: ignore
    RiskSnapshotPublisher = None  # type: ignore
    build_risk_server_from_config = None  # type: ignore

try:  # pragma: no cover - eksporter metryk może być niedostępny
    from bot_core.runtime.risk_metrics import RiskMetricsExporter  # type: ignore
except Exception:  # pragma: no cover
    RiskMetricsExporter = None  # type: ignore

try:  # pragma: no cover - PortfolioGovernor może nie istnieć w tej gałęzi
    from bot_core.portfolio import PortfolioGovernor  # type: ignore
except Exception:
    PortfolioGovernor = None  # type: ignore

try:  # pragma: no cover - sink telemetrii może być pominięty
    from bot_core.runtime.metrics_alerts import (  # type: ignore
        DEFAULT_UI_ALERTS_JSONL_PATH,
        UiTelemetryAlertSink,
    )
except Exception:  # pragma: no cover - brak telemetrii UI
    UiTelemetryAlertSink = None  # type: ignore
    DEFAULT_UI_ALERTS_JSONL_PATH = Path("logs/ui_telemetry_alerts.jsonl")

try:  # pragma: no cover - presety profili ryzyka mogą nie istnieć
    from bot_core.runtime.telemetry_risk_profiles import (  # type: ignore
        MetricsRiskProfileResolver,
        load_risk_profiles_with_metadata,
        reset_risk_profile_store,
        summarize_risk_profile,
    )
except Exception:  # pragma: no cover - brak presetów
    MetricsRiskProfileResolver = None  # type: ignore
    load_risk_profiles_with_metadata = None  # type: ignore
    reset_risk_profile_store = None  # type: ignore
    summarize_risk_profile = None  # type: ignore

_DEFAULT_ADAPTERS: dict[str, ExchangeAdapterFactory] = {
    "binance_spot": BinanceSpotAdapter,
    "binance_futures": BinanceFuturesAdapter,
    "kraken_spot": KrakenSpotAdapter,
    "kraken_futures": KrakenFuturesAdapter,
    "coinbase_spot": CoinbaseSpotAdapter,
    "coinbase_margin": CoinbaseMarginAdapter,
    "coinbase_futures": CoinbaseFuturesAdapter,
    "bitfinex_spot": BitfinexSpotAdapter,
    "deribit_futures": DeribitFuturesAdapter,
    "bitmex_futures": BitmexFuturesAdapter,
    "okx_spot": OKXSpotAdapter,
    "okx_margin": OKXMarginAdapter,
    "okx_futures": OKXFuturesAdapter,
    "nowa_gielda_spot": NowaGieldaSpotAdapter,
    "zonda_spot": ZondaSpotAdapter,
    "bybit_spot": BybitSpotAdapter,
    "bybit_margin": BybitMarginAdapter,
    "bybit_futures": BybitFuturesAdapter,
    "kucoin_spot": KuCoinSpotAdapter,
    "loopback_spot": LoopbackExchangeAdapter,
}

_MISSING = object()


def get_registered_adapter_factories() -> dict[str, ExchangeAdapterFactory]:
    """Zwraca aktualną mapę fabryk adapterów dostępnych w bootstrapie."""

    return dict(_DEFAULT_ADAPTERS)


def register_adapter_factory(
    name: str, factory: ExchangeAdapterFactory, *, override: bool = False
) -> None:
    """Dodaje lub aktualizuje wpis fabryki adaptera dostępnej w bootstrapie."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Nazwa fabryki adaptera musi być niepustym łańcuchem.")

    if not callable(factory):
        raise TypeError("Fabryka adaptera musi być wywoływalna.")

    normalized = name.strip()
    if normalized in _DEFAULT_ADAPTERS and not override:
        raise ValueError(
            f"Fabryka adaptera '{normalized}' jest już zarejestrowana – użyj override=True."
        )

    _DEFAULT_ADAPTERS[normalized] = factory


def unregister_adapter_factory(name: str) -> bool:
    """Usuwa fabrykę adaptera z domyślnego rejestru bootstrapu."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Nazwa fabryki adaptera musi być niepustym łańcuchem.")

    normalized = name.strip()
    return _DEFAULT_ADAPTERS.pop(normalized, None) is not None


def register_adapter_factory_from_path(
    name: str,
    target: str,
    *,
    override: bool = False,
) -> ExchangeAdapterFactory:
    """Rozwiązuje ścieżkę do obiektu i rejestruje go jako fabrykę adaptera."""

    factory = _load_callable_from_path(target)
    register_adapter_factory(name, factory, override=override)
    return factory


def _normalize_adapter_factory_spec(
    name: str,
    spec: object,
    *,
    source: str,
) -> tuple[ExchangeAdapterFactory | None, bool, bool]:
    """Zwraca fabrykę, flagę usunięcia i override dla zadeklarowanej specyfikacji."""

    override = False
    candidate = spec

    if isinstance(spec, Mapping):
        raw_override = spec.get("override")
        if raw_override is not None and not isinstance(raw_override, bool):
            raise TypeError(
                f"Pole 'override' dla fabryki '{name}' w {source} musi być wartością logiczną."
            )
        override = bool(raw_override)

        raw_remove = spec.get("remove")
        if raw_remove is not None and not isinstance(raw_remove, bool):
            raise TypeError(
                f"Pole 'remove' dla fabryki '{name}' w {source} musi być wartością logiczną."
            )
        if raw_remove:
            unexpected_keys = {"path", "factory", "callable"} & set(spec)
            if unexpected_keys:
                joined = ", ".join(sorted(unexpected_keys))
                raise ValueError(
                    f"Specyfikacja fabryki '{name}' w {source} ustawia remove=True i jednocześnie "
                    f"deklaruje klucze: {joined}."
                )
            return None, True, override

        if "factory" in spec:
            candidate = spec["factory"]
        elif "callable" in spec:
            candidate = spec["callable"]
        elif "path" in spec:
            candidate = spec["path"]
        else:
            raise ValueError(
                f"Specyfikacja fabryki '{name}' w {source} musi zawierać klucz 'path' lub 'factory'."
            )

    if candidate is None:
        return None, True, override

    if isinstance(candidate, str):
        path = candidate.strip()
        if not path:
            raise ValueError(
                f"Fabryka adaptera '{name}' w {source} wymaga niepustej ścieżki do obiektu."
            )
        factory = _load_callable_from_path(path)
        return factory, False, override

    if callable(candidate):
        return candidate, False, override

    raise TypeError(
        f"Fabryka adaptera '{name}' w {source} musi być wywoływalna lub ścieżką do obiektu."
    )


def _apply_adapter_factory_specs(
    factories: dict[str, ExchangeAdapterFactory],
    specs: Mapping[str, object],
    *,
    source: str,
    require_override: bool,
) -> None:
    """Aktualizuje lokalną mapę fabryk zgodnie ze specyfikacją."""

    if not isinstance(specs, Mapping):
        raise TypeError(
            f"Specyfikacja fabryk w {source} musi być mapowaniem nazw na definicje fabryk."
        )

    for raw_name, spec in specs.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Nazwy fabryk w {source} muszą być niepustymi łańcuchami znaków.")
        name = raw_name.strip()
        factory, remove, override = _normalize_adapter_factory_spec(
            name,
            spec,
            source=source,
        )

        if remove:
            factories.pop(name, None)
            continue

        effective_override = override or not require_override
        if name in factories and not effective_override:
            raise ValueError(
                f"Fabryka adaptera '{name}' w {source} jest już zdefiniowana – ustaw override=True."
            )

        factories[name] = factory


def parse_adapter_factory_cli_specs(
    entries: Sequence[str] | None,
) -> dict[str, object]:
    """Normalizuje deklaracje CLI na mapę specyfikacji fabryk adapterów."""

    if entries is None:
        return {}

    if not isinstance(entries, Sequence):
        raise TypeError("Lista specyfikacji fabryk musi być sekwencją łańcuchów.")

    result: dict[str, object] = {}
    for index, raw_entry in enumerate(entries, start=1):
        if not isinstance(raw_entry, str):
            raise TypeError("Specyfikacje fabryk przekazane przez CLI muszą być łańcuchami znaków.")

        entry = raw_entry.strip()
        if not entry:
            raise ValueError(f"Pusta specyfikacja fabryki na pozycji {index} w argumentach CLI.")

        if "=" not in entry:
            raise ValueError("Każda specyfikacja fabryki musi mieć format 'nazwa=wartość'.")

        name_part, spec_part = entry.split("=", 1)
        name = name_part.strip()
        spec = spec_part.strip()

        if not name:
            raise ValueError(f"Specyfikacja fabryki na pozycji {index} nie ma poprawnej nazwy.")

        if not spec:
            raise ValueError(f"Specyfikacja fabryki '{name}' nie ma zdefiniowanej wartości.")

        if name in result:
            raise ValueError(f"Fabryka '{name}' została podana wielokrotnie w argumentach CLI.")

        lowered = spec.lower()
        if lowered in {"!remove", "remove"}:
            result[name] = {"remove": True}
            continue

        if lowered.startswith("json:"):
            payload = spec[5:].lstrip()
            if not payload:
                raise ValueError(
                    f"Specyfikacja fabryki '{name}' ma prefiks json:, ale nie zawiera ładunku."
                )
            try:
                decoded = json.loads(payload)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensywnie
                raise ValueError(
                    f"Nie udało się zdekodować JSON dla fabryki '{name}' w argumencie CLI."
                ) from exc
            if not isinstance(decoded, Mapping):
                raise TypeError(
                    f"Specyfikacja json: dla fabryki '{name}' musi dekodować się do mapowania."
                )
            result[name] = dict(decoded)
            continue

        if spec.startswith("{"):
            try:
                decoded = json.loads(spec)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensywnie
                raise ValueError(
                    f"Nie udało się zdekodować JSON dla fabryki '{name}' w argumencie CLI."
                ) from exc
            if not isinstance(decoded, Mapping):
                raise TypeError(f"Specyfikacja JSON dla fabryki '{name}' musi być mapowaniem.")
            result[name] = dict(decoded)
            continue

        result[name] = spec

    return result


@contextmanager
def temporary_adapter_factories(
    *,
    add: Mapping[str, ExchangeAdapterFactory] | None = None,
    remove: Iterable[str] | None = None,
    override: bool = False,
) -> Iterator[dict[str, ExchangeAdapterFactory]]:
    """Tymczasowo modyfikuje rejestr fabryk adapterów w kontrolowanym kontekście."""

    additions: dict[str, ExchangeAdapterFactory] = {}
    if add is not None and not isinstance(add, Mapping):
        raise TypeError("Parametr 'add' musi być mapowaniem.")

    if add:
        for raw_name, factory in add.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("Nazwy fabryk w 'add' muszą być niepustymi łańcuchami.")
            if not callable(factory):
                raise TypeError("Fabryki dodawane w 'add' muszą być wywoływalne.")
            normalized = raw_name.strip()
            if normalized in additions:
                raise ValueError(
                    f"Fabryka adaptera '{normalized}' została podana wielokrotnie w 'add'."
                )
            additions[normalized] = factory

    removals: list[str] = []
    if remove is not None and not isinstance(remove, Iterable):
        raise TypeError("Parametr 'remove' musi być iterowalny.")

    if remove:
        for raw_name in remove:
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("Nazwy fabryk w 'remove' muszą być niepustymi łańcuchami.")
            normalized = raw_name.strip()
            if normalized not in removals:
                removals.append(normalized)

    overlap = [name for name in removals if name in additions]
    if overlap:
        joined = ", ".join(sorted(overlap))
        raise ValueError(f"Nie można jednocześnie usuwać i dodawać tych samych fabryk: {joined}.")

    snapshot: dict[str, object] = {}
    try:
        for name in removals:
            snapshot[name] = _DEFAULT_ADAPTERS.pop(name, _MISSING)

        for name, factory in additions.items():
            existing = _DEFAULT_ADAPTERS.get(name, _MISSING)
            if existing is not _MISSING and not override and name not in snapshot:
                raise ValueError(
                    f"Fabryka adaptera '{name}' jest już zarejestrowana – użyj override=True."
                )
            if name not in snapshot:
                snapshot[name] = existing
            _DEFAULT_ADAPTERS[name] = factory

        yield get_registered_adapter_factories()
    finally:
        for name, previous in reversed(list(snapshot.items())):
            if previous is _MISSING:
                _DEFAULT_ADAPTERS.pop(name, None)
            else:
                _DEFAULT_ADAPTERS[name] = previous  # type: ignore[assignment]


def _load_callable_from_path(target: str) -> Callable[..., Any]:
    """Resolve dotted/colon-separated path to a callable."""

    if not isinstance(target, str) or not target.strip():
        raise ValueError("Ścieżka do funkcji pipeline'u musi być niepustym łańcuchem.")

    module_path: str
    attr_path: str
    if ":" in target:
        module_path, attr_path = target.split(":", 1)
    else:
        module_path, sep, attr_path = target.rpartition(".")
        if not sep:
            raise ValueError(f"Nie można wyznaczyć modułu dla ścieżki '{target}'.")
    module = importlib.import_module(module_path)
    current: object = module
    for part in attr_path.split("."):
        if not part:
            raise ValueError(f"Nieprawidłowy fragment ścieżki w '{target}'.")
        current = getattr(current, part)
    if not callable(current):
        raise TypeError(f"Obiekt wskazany przez '{target}' nie jest wywoływalny.")
    return current


_LOGGER = logging.getLogger(__name__)


def _require_yaml() -> ModuleType:
    try:
        return importlib.import_module("yaml")
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "Brak opcjonalnej zależności 'PyYAML'. Zainstaluj pakiet PyYAML, "
            "aby korzystać z konfiguracji YAML."
        ) from exc


try:  # pragma: no cover - w środowiskach developerskich manifest może nie istnieć
    verify_bundle_integrity()
except RuntimeIntegrityError:
    _LOGGER.debug("Pomijam kontrolę integralności pakietu runtime.", exc_info=True)


def _enforce_installation_hardware() -> None:
    """Blocks runtime when hardware fingerprint lock rejects current machine."""

    try:
        lock = load_fingerprint_lock()
    except FingerprintLockError as exc:
        emit_alert(
            "Nie udało się wczytać blokady fingerprintu urządzenia.",
            severity=AlertSeverity.CRITICAL,
            source="security.hardware",
            context={"error": str(exc)},
        )
        _LOGGER.critical("Błąd blokady fingerprintu: %s", exc)
        raise RuntimeError(str(exc)) from exc

    if lock is None:
        return

    try:
        verify_local_hardware(lock, generator=DeviceFingerprintGenerator())
    except FingerprintLockError as exc:
        emit_alert(
            "Fingerprint urządzenia nie zgadza się z blokadą instalacyjną – zatrzymuję runtime.",
            severity=AlertSeverity.CRITICAL,
            source="security.hardware",
            context={"lock_path": str(lock.path)},
            exception=exc,
        )
        _LOGGER.critical(
            "Blokada fingerprintu odrzuciła uruchomienie na tym sprzęcie (%s)",
            lock.path,
        )
        raise RuntimeError(str(exc)) from exc
    except FingerprintError as exc:  # pragma: no cover - defensywne logowanie generatora
        emit_alert(
            "Nie udało się odczytać fingerprintu urządzenia.",
            severity=AlertSeverity.CRITICAL,
            source="security.hardware",
            context={"lock_path": str(lock.path)},
            exception=exc,
        )
        _LOGGER.critical(
            "Generator fingerprintu zgłosił błąd podczas weryfikacji blokady",
            exc_info=True,
        )
        raise RuntimeError(str(exc)) from exc


def _resolve_ai_manager_class() -> type[Any] | None:
    """Zwraca klasę AIManager, ponawiając import przy pierwszym użyciu."""

    global AIManager
    manager_cls: object = AIManager
    if isinstance(manager_cls, type):
        return manager_cls
    try:
        module = importlib.import_module("bot_core.ai.manager")
    except Exception:  # pragma: no cover - diagnostyka pomocnicza
        _LOGGER.debug(
            "Nie udało się leniwie załadować modułu bot_core.ai.manager.",
            exc_info=True,
        )
        return None
    manager_cls = getattr(module, "AIManager", None)
    if not isinstance(manager_cls, type):
        return None
    AIManager = manager_cls
    return manager_cls


@dataclass(slots=True, frozen=True)
class RuntimeEntrypoint:
    """Deklaracja punktu wejścia korzystającego z bootstrap_environment."""

    name: str
    environment: str
    description: str | None
    controller: str | None
    strategy: str | None
    risk_profile: str | None
    tags: tuple[str, ...]
    bootstrap_required: bool
    trusted_auto_confirm: bool


def catalog_runtime_entrypoints(core_config: CoreConfig) -> dict[str, RuntimeEntrypoint]:
    """Buduje indeks punktów wejścia zadeklarowanych w konfiguracji."""

    result: dict[str, RuntimeEntrypoint] = {}
    entrypoint_cfg = getattr(core_config, "runtime_entrypoints", {}) or {}
    for name, cfg in entrypoint_cfg.items():
        tags = tuple(getattr(cfg, "tags", ()) or ())
        result[name] = RuntimeEntrypoint(
            name=name,
            environment=cfg.environment,
            description=getattr(cfg, "description", None),
            controller=getattr(cfg, "controller", None),
            strategy=getattr(cfg, "strategy", None),
            risk_profile=getattr(cfg, "risk_profile", None),
            tags=tags,
            bootstrap_required=bool(getattr(cfg, "bootstrap", True)),
            trusted_auto_confirm=bool(getattr(cfg, "trusted_auto_confirm", False)),
        )
    return result


def resolve_runtime_entrypoint(
    entrypoint_name: str,
    *,
    config_path: str | Path,
    secret_manager: SecretManager | None = None,
    adapter_factories: Mapping[str, ExchangeAdapterFactory] | None = None,
    risk_profile_name: str | None = None,
    bootstrap: bool | None = None,
) -> tuple[RuntimeEntrypoint, BootstrapContext | None]:
    """Zwraca deklarację punktu wejścia i opcjonalnie inicjalizuje runtime."""

    core_config = load_core_config(config_path)
    entrypoints = catalog_runtime_entrypoints(core_config)
    if entrypoint_name not in entrypoints:
        available = ", ".join(sorted(entrypoints)) or "<none>"
        raise KeyError(
            f"Punkt wejścia '{entrypoint_name}' nie istnieje w konfiguracji. Dostępne: {available}."
        )

    entrypoint = entrypoints[entrypoint_name]
    should_bootstrap = entrypoint.bootstrap_required if bootstrap is None else bool(bootstrap)
    context: BootstrapContext | None = None
    effective_profile = risk_profile_name or entrypoint.risk_profile

    if should_bootstrap:
        if secret_manager is None:
            raise ValueError(
                "resolve_runtime_entrypoint wymaga SecretManager, gdy bootstrap jest aktywny."
            )
        context = bootstrap_environment(
            entrypoint.environment,
            config_path=config_path,
            secret_manager=secret_manager,
            adapter_factories=adapter_factories,
            risk_profile_name=effective_profile,
            core_config=core_config,
        )

    return entrypoint, context


def prepare_runtime_bootstrap_config(
    *,
    config_path: str | Path | None = None,
    secret_manager: SecretManager | None = None,
    runtime_paths: RuntimePaths | None = None,
    environ: Mapping[str, str] | None = None,
) -> RuntimeBootstrapConfig:
    """Normalizuje argumenty bootstrapu do struktury konfiguracyjnej.

    Funkcja umożliwia wstrzykiwanie mapy zmiennych środowiskowych (``environ``)
    w testach, aby uniknąć globalnych efektów ubocznych przy rozwiązywaniu
    ścieżki konfiguracji.
    """

    if secret_manager is None:
        raise ValueError("prepare_runtime_bootstrap_config wymaga SecretManager")

    resolved_config_path = (
        resolve_core_config_path(environ=environ)
        if config_path is None
        else Path(config_path).expanduser()
    )

    return RuntimeBootstrapConfig(
        config_path=resolved_config_path,
        secret_manager=secret_manager,
        runtime_paths=runtime_paths,
    )


def _build_ui_alert_audit_metadata(
    router: DefaultAlertRouter | None,
    *,
    requested_backend: str | None,
) -> dict[str, object]:
    from bot_core.runtime import observability as _observability

    metadata: object = _observability.build_ui_alert_audit_metadata(
        router, requested_backend=requested_backend
    )
    if not isinstance(metadata, dict):
        raise TypeError("Metadane audytu alertów UI muszą być słownikiem.")
    return metadata


def _config_value(source: object, *names: str) -> Any:
    """Zwraca pierwszą niepustą wartość z obiektu konfiguracji."""

    if source is None:
        return None
    if isinstance(source, Mapping):
        for name in names:
            if name in source and source[name] is not None:
                return source[name]
    for name in names:
        if hasattr(source, name):
            value = getattr(source, name)
            if value is not None:
                return value
    return None


def _load_initial_tco_costs(
    config: Any,
    orchestrator: Any,
    portfolio_governor: Any | None = None,
) -> tuple[str | None, Sequence[str]]:
    """Ładuje raporty TCO z konfiguracji do DecisionOrchestratora."""

    warnings: list[str] = []
    tco_config = getattr(config, "tco", None)
    if not tco_config:
        return None, ()

    warn_age = _config_value(tco_config, "warn_report_age_hours")
    max_age = _config_value(tco_config, "max_report_age_hours")
    try:
        warn_age = float(warn_age) if warn_age is not None else None
    except (TypeError, ValueError):  # pragma: no cover - defensywnie
        _LOGGER.debug("Nie można zinterpretować warn_report_age_hours=%r", warn_age)
        warn_age = None
    try:
        max_age = float(max_age) if max_age is not None else None
    except (TypeError, ValueError):  # pragma: no cover - defensywnie
        _LOGGER.debug("Nie można zinterpretować max_report_age_hours=%r", max_age)
        max_age = None

    report_paths_attr = getattr(tco_config, "report_paths", None)
    if not report_paths_attr:
        report_paths_attr = getattr(tco_config, "reports", ())
    report_paths = tuple(report_paths_attr or ())
    require_at_startup = bool(getattr(tco_config, "require_at_startup", False))
    now = datetime.now(timezone.utc)
    for raw_path in report_paths:
        path = Path(str(raw_path)).expanduser()
        try:
            stat_result = path.stat()
        except FileNotFoundError:
            warning = f"missing:{path}"
            warnings.append(warning)
            _LOGGER.warning("Raport TCO %s nie istnieje", path)
            continue

        age_seconds = max(0.0, now.timestamp() - stat_result.st_mtime)
        age_hours = age_seconds / 3600.0
        if max_age is not None and age_hours >= max_age:
            warning = f"stale_critical:{path}:{age_hours:.2f}h"
            warnings.append(warning)
            _LOGGER.error(
                "Raport TCO %s jest starszy niż maksymalne %s godzin (wiek %.2f h)",
                path,
                max_age,
                age_hours,
            )
            continue
        if warn_age is not None and age_hours >= warn_age:
            warning = f"stale_warning:{path}:{age_hours:.2f}h"
            warnings.append(warning)
            _LOGGER.warning(
                "Raport TCO %s jest starszy niż zalecane %s godzin (wiek %.2f h)",
                path,
                warn_age,
                age_hours,
            )
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except FileNotFoundError:
            warning = f"missing:{path}"
            warnings.append(warning)
            _LOGGER.warning("Raport TCO %s nie istnieje", path)
            continue
        except Exception:
            warning = f"invalid:{path}"
            warnings.append(warning)
            _LOGGER.warning("Nie udało się wczytać raportu TCO %s", path, exc_info=True)
            continue

        loaded = True
        loaded_path = str(path)
        if orchestrator is not None:
            try:
                orchestrator.update_costs_from_report(payload)
            except Exception:
                warning = f"update_failed:{path}"
                warnings.append(warning)
                _LOGGER.warning(
                    "Nie udało się załadować raportu TCO %s do DecisionOrchestratora",
                    path,
                    exc_info=True,
                )
            else:
                loaded = True
        if portfolio_governor is not None:
            try:
                portfolio_governor.update_costs_from_report(payload)
            except Exception:  # pragma: no cover - defensywnie
                _LOGGER.debug(
                    "Nie udało się zaktualizować kosztów TCO w PortfolioGovernor %s",
                    path,
                    exc_info=True,
                )
            else:
                loaded = True
        if loaded:
            _LOGGER.info("Załadowano raport TCO: %s", path)
            return loaded_path, tuple(warnings)

    if require_at_startup:
        warnings.append("missing_required_tco_report")
        _LOGGER.error(
            "Wymagany raport TCO nie został znaleziony (kandydaci=%s)",
            [str(path) for path in report_paths],
        )
    return None, tuple(warnings)


try:  # pragma: no cover - mechanizm aktywny jedynie w środowiskach testowych
    import builtins as _builtins

    if getattr(_builtins, "_load_initial_tco_costs", None) is None:
        setattr(_builtins, "_load_initial_tco_costs", _load_initial_tco_costs)
except Exception:  # pragma: no cover - alternatywne interpretery bez builtins
    pass


def _initialize_runtime_tco_reporter(
    config: Any,
    *,
    environment: EnvironmentConfig,
    risk_profile: str,
    runtime_paths: RuntimePaths,
) -> RuntimeTCOReporter | None:
    """Buduje usługę raportowania TCO w runtime, jeśli konfiguracja ją aktywuje."""

    enabled = bool(getattr(config, "runtime_enabled", False))
    directory_value = getattr(config, "runtime_report_directory", None)
    if not enabled and not directory_value:
        return None

    if directory_value:
        directory = Path(str(directory_value)).expanduser()
    else:
        directory = runtime_paths.resolve_data_path(None, default="tco_runtime")

    basename = getattr(config, "runtime_report_basename", None)
    formats = getattr(config, "runtime_export_formats", None)
    flush_events = getattr(config, "runtime_flush_events", None)
    flush_normalized = (
        int(flush_events) if flush_events is not None and flush_events not in ("", 0) else None
    )
    clear_after_export = bool(getattr(config, "runtime_clear_after_export", False))

    signing_key_env = getattr(config, "runtime_signing_key_env", None)
    signing_key: bytes | None = None
    if signing_key_env:
        env_value = os.environ.get(signing_key_env)
        if env_value:
            signing_key = env_value.encode("utf-8")
        else:
            _LOGGER.warning(
                "Runtime TCO signing key env %s is not set – artifacts will not be signed.",
                signing_key_env,
            )

    signing_key_id = getattr(config, "runtime_signing_key_id", None)
    metadata = dict(getattr(config, "runtime_metadata", {}) or {})
    metadata.setdefault("environment", environment.name)
    metadata.setdefault("exchange", environment.exchange)
    metadata.setdefault("risk_profile", risk_profile)
    metadata.setdefault(
        "controller", getattr(environment, "default_controller", None) or environment.name
    )
    cost_limit = getattr(config, "runtime_cost_limit_bps", None)

    try:
        reporter = RuntimeTCOReporter(
            output_dir=directory,
            basename=basename,
            export_formats=formats,
            flush_events=flush_normalized,
            clear_after_export=clear_after_export,
            signing_key=signing_key,
            signing_key_id=signing_key_id,
            metadata=metadata,
            cost_limit_bps=cost_limit,
        )
    except Exception:  # pragma: no cover - reporter jest opcjonalny
        _LOGGER.exception("Nie udało się zainicjalizować RuntimeTCOReporter")
        return None

    return reporter


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):  # pragma: no cover - defensywne parsowanie
        return None


def _normalize_paper_execution_settings(
    environment: EnvironmentConfig, runtime_paths: RuntimePaths
) -> MutableMapping[str, Any]:
    if environment.environment not in {Environment.PAPER, Environment.TESTNET}:
        raise ValueError(
            "Paper execution settings are available only for paper/testnet environments"
        )

    raw_adapter = getattr(environment, "adapter_settings", {}) or {}
    raw_settings = raw_adapter.get("paper_trading", {}) or {}

    try:
        base_path = runtime_paths.data_cache_root
        if not base_path.is_absolute():
            base_path = base_path.resolve(strict=False)
    except Exception:  # pragma: no cover - fallback na ścieżkę absolutną
        base_path = runtime_paths.data_cache_root

    valuation_asset = str(raw_settings.get("valuation_asset", "USDT")).upper()
    allowed_quotes = {
        *(str(asset).upper() for asset in raw_settings.get("quote_assets", (valuation_asset,))),
    }

    initial_balances = {
        str(asset).upper(): float(amount)
        for asset, amount in (raw_settings.get("initial_balances", {}) or {}).items()
    }
    for quote in allowed_quotes:
        initial_balances.setdefault(quote, 100_000.0)

    default_market = raw_settings.get("default_market", {}) or {}
    market_overrides = {
        str(symbol): {str(k): v for k, v in entry.items()}
        for symbol, entry in (raw_settings.get("markets", {}) or {}).items()
    }

    ledger_directory_setting = raw_settings.get("ledger_directory")
    if ledger_directory_setting is None:
        ledger_directory: Path | None = base_path / "audit" / "ledger"
    else:
        text = str(ledger_directory_setting).strip()
        if not text:
            ledger_directory = None
        else:
            candidate = Path(text).expanduser()
            ledger_directory = candidate if candidate.is_absolute() else (base_path / candidate)

    ledger_filename_pattern = str(
        raw_settings.get("ledger_filename_pattern", "ledger-%Y%m%d.jsonl")
    )
    ledger_retention_days_raw = raw_settings.get("ledger_retention_days", 730)
    if ledger_retention_days_raw in (None, ""):
        ledger_retention_days = None
    else:
        try:
            ledger_retention_days = int(float(ledger_retention_days_raw))
        except (TypeError, ValueError):  # pragma: no cover - diagnostyka konfiguracji
            ledger_retention_days = 730

    return {
        "valuation_asset": valuation_asset,
        "allowed_quotes": allowed_quotes,
        "initial_balances": initial_balances,
        "default_market": default_market,
        "market_overrides": market_overrides,
        "position_size": float(raw_settings.get("position_size", 0.1) or 0.0),
        "default_leverage": float(raw_settings.get("default_leverage", 1.0) or 1.0),
        "portfolio_id": str(raw_settings.get("portfolio_id", environment.name)),
        "maker_fee": float(raw_settings.get("maker_fee", 0.0004)),
        "taker_fee": float(raw_settings.get("taker_fee", 0.0006)),
        "slippage_bps": float(raw_settings.get("slippage_bps", 5.0)),
        "ledger_directory": ledger_directory,
        "ledger_filename_pattern": ledger_filename_pattern,
        "ledger_retention_days": ledger_retention_days,
        "ledger_fsync": bool(raw_settings.get("ledger_fsync", False)),
    }


def _build_paper_execution_markets(
    *,
    core_config: CoreConfig,
    environment: EnvironmentConfig,
    paper_settings: Mapping[str, Any],
) -> Mapping[str, Any]:
    if PaperMarketMetadata is None:
        return {}

    universe_name = getattr(environment, "instrument_universe", None)
    if not universe_name:
        _LOGGER.warning(
            "Środowisko %s nie ma zdefiniowanego instrument_universe – pomijam PaperTradingExecutionService.",
            environment.name,
        )
        return {}

    universes = getattr(core_config, "instrument_universes", {}) or {}
    try:
        universe: InstrumentUniverseConfig = universes[universe_name]
    except KeyError:
        _LOGGER.warning(
            "Konfiguracja nie zawiera uniwersum '%s' wymaganego przez środowisko %s.",
            universe_name,
            environment.name,
        )
        return {}

    markets: dict[str, Any] = {}
    default_market = paper_settings["default_market"]  # type: ignore[index]
    overrides: Mapping[str, Mapping[str, Any]] = paper_settings["market_overrides"]  # type: ignore[index]

    for instrument in getattr(universe, "instruments", ()):
        symbol = getattr(instrument, "exchange_symbols", {}).get(environment.exchange)
        if not symbol:
            continue
        quote = str(getattr(instrument, "quote_asset", "")).upper()
        if quote not in paper_settings["allowed_quotes"]:  # type: ignore[index]
            continue

        override = overrides.get(symbol, {})
        market = PaperMarketMetadata(
            base_asset=str(getattr(instrument, "base_asset", "")).upper(),
            quote_asset=quote,
            min_quantity=float(
                override.get("min_quantity", default_market.get("min_quantity", 0.0))
            ),
            min_notional=float(
                override.get("min_notional", default_market.get("min_notional", 0.0))
            ),
            step_size=_optional_float(override.get("step_size", default_market.get("step_size"))),
            tick_size=_optional_float(override.get("tick_size", default_market.get("tick_size"))),
        )
        markets[symbol] = market

    return markets


def _initialize_paper_execution_service(
    *,
    core_config: CoreConfig,
    environment: EnvironmentConfig,
    risk_profile: str,
    runtime_paths: RuntimePaths,
) -> CoreExecutionService | None:
    if CoreExecutionService is None or PaperTradingExecutionService is None:
        return None

    try:
        settings = _normalize_paper_execution_settings(environment, runtime_paths)
    except Exception:  # pragma: no cover - diagnostyka konfiguracji
        _LOGGER.debug(
            "Nie udało się znormalizować konfiguracji paper trading dla środowiska %s.",
            environment.name,
            exc_info=True,
        )
        return None

    markets = _build_paper_execution_markets(
        core_config=core_config,
        environment=environment,
        paper_settings=settings,
    )
    if not markets:
        return None

    try:
        service = PaperTradingExecutionService(
            markets,
            initial_balances=settings["initial_balances"],  # type: ignore[arg-type]
            maker_fee=float(settings["maker_fee"]),
            taker_fee=float(settings["taker_fee"]),
            slippage_bps=float(settings["slippage_bps"]),
            ledger_directory=settings["ledger_directory"],
            ledger_filename_pattern=str(settings["ledger_filename_pattern"]),
            ledger_retention_days=settings["ledger_retention_days"],  # type: ignore[arg-type]
            ledger_fsync=bool(settings["ledger_fsync"]),
        )
    except Exception:  # pragma: no cover - diagnostyka inicjalizacji
        _LOGGER.exception(
            "Nie udało się zainicjalizować PaperTradingExecutionService dla środowiska %s.",
            environment.name,
        )
        return None

    _LOGGER.info(
        "PaperTradingExecutionService aktywny (środowisko=%s, profil=%s, rynki=%s)",
        environment.name,
        risk_profile,
        ",".join(sorted(markets)) or "<none>",
    )
    return service


def _normalize_sequence(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, Mapping):
        return ()
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        return ()
    normalized: list[str] = []
    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            normalized.append(text)
    return tuple(normalized)


def _load_raw_runtime_entrypoints(core_config: CoreConfig) -> Mapping[str, Any]:
    source_path = getattr(core_config, "source_path", None)
    if not source_path:
        return {}
    candidate = Path(str(source_path))
    try:
        raw_text = candidate.read_text(encoding="utf-8")
    except Exception:  # pragma: no cover - diagnostyka konfiguracji
        _LOGGER.debug(
            "Nie udało się wczytać pliku konfiguracji CoreConfig (path=%s)",
            candidate,
            exc_info=True,
        )
        return {}
    try:
        yaml = _require_yaml()
        parsed = yaml.safe_load(raw_text)
    except Exception:  # pragma: no cover - diagnostyka formatu YAML
        _LOGGER.debug(
            "Nie udało się sparsować YAML konfiguracji core (path=%s)",
            candidate,
            exc_info=True,
        )
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    entrypoints = parsed.get("runtime_entrypoints")
    if isinstance(entrypoints, Mapping):
        return entrypoints
    return {}


def _get_profile_value(profile: Any, field_name: str) -> Any:
    if profile is None:
        return None
    if isinstance(profile, Mapping):
        return profile.get(field_name)
    return getattr(profile, field_name, None)


def build_live_readiness_checklist(
    *,
    core_config: CoreConfig,
    environment: EnvironmentConfig,
    risk_profile_name: str,
    risk_profile_config: RiskProfileConfig | Mapping[str, Any] | None,
    alert_router: DefaultAlertRouter,
    alert_channels: Mapping[str, AlertChannel],
    audit_log: AlertAuditLog,
    document_root: str | Path | None = None,
) -> tuple[Mapping[str, Any], ...]:
    checklist: list[Mapping[str, Any]] = []

    root_path: Path | None = None
    if document_root is not None:
        try:
            root_path = Path(document_root).expanduser().resolve()
        except Exception:  # pragma: no cover - defensywne zabezpieczenie
            root_path = Path(document_root)

    raw_entrypoints = _load_raw_runtime_entrypoints(core_config)
    compliance_details: list[Mapping[str, Any]] = []
    compliance_ok = False

    def _get_value(source: Any, key: str) -> Any:
        if isinstance(source, Mapping):
            return source.get(key)
        return getattr(source, key, None)

    def _normalize_text(value: Any) -> str | None:
        if value in (None, "", False):
            return None
        text = str(value).strip()
        return text or None

    for entry_name, entry in raw_entrypoints.items():
        if not isinstance(entry, Mapping):
            continue
        entry_environment = str(entry.get("environment", "")).strip()
        if entry_environment != environment.name:
            continue
        compliance_source = entry.get("compliance")
        entry_profile = str(entry.get("risk_profile", "")).strip()
        details: dict[str, Any] = {
            "entrypoint": entry_name,
            "risk_profile": entry_profile or None,
            "bootstrap_risk_profile": risk_profile_name,
        }
        reasons: list[str] = []
        status_ok = True
        signoffs: tuple[str, ...] = ()
        if not isinstance(compliance_source, Mapping):
            status_ok = False
            reasons.append("missing compliance declaration")
        else:
            if not bool(compliance_source.get("live_allowed")):
                status_ok = False
                reasons.append("live mode disabled")
            if not bool(compliance_source.get("signed")):
                status_ok = False
                reasons.append("unsigned compliance packet")
            allowed_profiles = _normalize_sequence(compliance_source.get("risk_profiles"))
            if allowed_profiles and risk_profile_name not in allowed_profiles:
                status_ok = False
                reasons.append("risk profile not permitted")
            signoffs = _normalize_sequence(
                compliance_source.get("signoffs") or compliance_source.get("signatures")
            )
            require_signoff = compliance_source.get("require_signoff")
            if require_signoff is None:
                require_signoff = True
            if bool(require_signoff) and not signoffs:
                status_ok = False
                reasons.append("missing sign-off")
        details["signoffs"] = signoffs
        if status_ok:
            compliance_ok = True
            details["status"] = "ok"
        else:
            details["status"] = "blocked"
            if reasons:
                details["reasons"] = tuple(reasons)
        compliance_details.append(details)

    if not compliance_details:
        compliance_details.append(
            {
                "entrypoint": None,
                "status": "blocked",
                "reasons": ("no runtime entrypoints bound to environment",),
                "signoffs": (),
            }
        )

    checklist.append(
        {
            "item": "kyc_aml_signoff",
            "status": "ok" if compliance_ok else "blocked",
            "description": (
                "Potwierdź podpisy KYC/AML, zgodę compliance i wymagane sign-offy przed uruchomieniem live."
            ),
            "details": tuple(compliance_details),
        }
    )

    live_checklist_config = getattr(environment, "live_readiness", None)
    if live_checklist_config:
        checklist_signed = bool(_get_value(live_checklist_config, "signed"))
        checklist_signers = _normalize_sequence(_get_value(live_checklist_config, "signed_by"))
        checklist_signed_at = _normalize_text(_get_value(live_checklist_config, "signed_at"))
        checklist_signature_path = _normalize_text(
            _get_value(live_checklist_config, "signature_path")
        )
        checklist_id = _normalize_text(_get_value(live_checklist_config, "checklist_id"))
        declared_required = set(
            _normalize_sequence(_get_value(live_checklist_config, "required_documents"))
        )
        documents = _get_value(live_checklist_config, "documents") or ()
        document_details: list[Mapping[str, Any]] = []
        document_names: set[str] = set()
        required_from_docs: set[str] = set()
        documents_ok = True
        for raw_doc in documents:
            doc_name = _normalize_text(_get_value(raw_doc, "name"))
            if not doc_name:
                continue
            document_names.add(doc_name)
            doc_path = _normalize_text(
                _get_value(raw_doc, "path") or _get_value(raw_doc, "location")
            )
            doc_sha = _normalize_text(
                _get_value(raw_doc, "sha256") or _get_value(raw_doc, "checksum")
            )
            doc_signature_path = _normalize_text(
                _get_value(raw_doc, "signature_path") or _get_value(raw_doc, "signature")
            )
            doc_signed = bool(_get_value(raw_doc, "signed"))
            doc_signers = _normalize_sequence(_get_value(raw_doc, "signed_by"))
            doc_signed_at = _normalize_text(_get_value(raw_doc, "signed_at"))
            doc_required_flag = _get_value(raw_doc, "required")
            doc_required = True if doc_required_flag in (None, "") else bool(doc_required_flag)
            if doc_required:
                required_from_docs.add(doc_name)
            required_for_check = doc_required or doc_name in declared_required
            doc_ok = True
            doc_reasons: list[str] = []
            if required_for_check:
                if not doc_signed:
                    doc_ok = False
                    doc_reasons.append("document not signed")
                if doc_signed and not doc_signers:
                    doc_ok = False
                    doc_reasons.append("missing signer entries")
                if doc_signed and not doc_signature_path:
                    doc_ok = False
                    doc_reasons.append("missing signature artifact")
                if not doc_sha:
                    doc_ok = False
                    doc_reasons.append("missing sha256 digest")
            detail: dict[str, Any] = {
                "name": doc_name,
                "required": required_for_check,
                "path": doc_path,
                "sha256": doc_sha,
                "signed": doc_signed,
                "signed_by": doc_signers,
                "status": "ok" if doc_ok or not required_for_check else "blocked",
            }
            if doc_signature_path:
                detail["signature_path"] = doc_signature_path
            if doc_signed_at:
                detail["signed_at"] = doc_signed_at
            if doc_reasons:
                detail["reasons"] = tuple(doc_reasons)
            if not doc_ok and required_for_check:
                documents_ok = False
                detail["status"] = "blocked"
            document_details.append(detail)

        required_targets = declared_required | required_from_docs
        missing_required = required_targets - document_names
        if missing_required:
            documents_ok = False
            for missing in sorted(missing_required):
                document_details.append(
                    {
                        "name": missing,
                        "required": True,
                        "status": "missing",
                        "reasons": ("document metadata not provided",),
                    }
                )

        checklist_reasons: list[str] = []
        if not checklist_signed:
            checklist_reasons.append("checklist not signed")
        if checklist_signed and not checklist_signers:
            checklist_reasons.append("missing checklist signers")
        if checklist_signed and not checklist_signature_path:
            checklist_reasons.append("missing checklist signature artifact")

        documents_status_ok = documents_ok and not checklist_reasons

        checklist_details: dict[str, Any] = {
            "checklist_id": checklist_id,
            "signed": checklist_signed,
            "signed_by": checklist_signers,
            "signed_at": checklist_signed_at,
            "signature_path": checklist_signature_path,
            "status": "ok" if not checklist_reasons else "blocked",
        }
        if checklist_reasons:
            checklist_details["reasons"] = tuple(checklist_reasons)
        checklist.append(
            {
                "item": "live_checklist",
                "status": "ok" if documents_status_ok else "blocked",
                "description": (
                    "Zweryfikuj podpisaną checklistę LIVE oraz komplet dokumentów (ryzyko, licencja, alerting)."
                ),
                "details": {
                    "checklist": checklist_details,
                    "documents": tuple(document_details),
                },
            }
        )

    risk_limits_fields = {
        "max_daily_loss_pct": _get_profile_value(risk_profile_config, "max_daily_loss_pct"),
        "hard_drawdown_pct": _get_profile_value(risk_profile_config, "hard_drawdown_pct"),
        "max_position_pct": _get_profile_value(risk_profile_config, "max_position_pct"),
        "max_open_positions": _get_profile_value(risk_profile_config, "max_open_positions"),
    }

    def _is_positive(value: Any) -> bool:
        try:
            return float(value) > 0.0
        except (TypeError, ValueError):
            return False

    limits_ok = all(
        _is_positive(risk_limits_fields[key])
        for key in ("max_daily_loss_pct", "hard_drawdown_pct", "max_position_pct")
    )

    checklist.append(
        {
            "item": "risk_limits",
            "status": "ok" if limits_ok else "blocked",
            "description": "Zweryfikuj limity profilu ryzyka (drawdown, dzienna strata, ekspozycja).",
            "details": risk_limits_fields,
        }
    )

    channels_configured = bool(alert_channels)
    audit_backend = audit_log.__class__.__name__ if audit_log is not None else None
    throttle_enabled = bool(getattr(alert_router, "throttle", None))

    checklist.append(
        {
            "item": "alerting",
            "status": "ok"
            if channels_configured and audit_backend and throttle_enabled
            else "blocked",
            "description": "Upewnij się, że kanały alertów i audyt są aktywne przed startem live.",
            "details": {
                "channels": tuple(sorted(alert_channels)),
                "audit_backend": audit_backend,
                "throttle_enabled": throttle_enabled,
            },
        }
    )

    return tuple(checklist)


# Zachowujemy zgodność wsteczną dla modułów importujących poprzednią nazwę.
_build_live_readiness_checklist = build_live_readiness_checklist


class LiveSignatureVerificationError(RuntimeError):
    """Błąd zgłaszany, gdy dokumenty LIVE nie przechodzą weryfikacji podpisów."""

    def __init__(
        self,
        message: str,
        *,
        partial_verification: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.partial_verification = partial_verification


def _normalize_signature_identifier(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return normalized.lower()


def _resolve_live_document_path(path_value: str, *, document_root: Path | None) -> Path:
    candidate = Path(path_value).expanduser()
    if not candidate.is_absolute() and document_root is not None:
        candidate = (document_root / candidate).expanduser()
    return candidate.resolve(strict=False)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _extract_payload_sha256(payload: Mapping[str, Any]) -> str | None:
    def _normalize(candidate: object) -> str | None:
        if isinstance(candidate, str):
            normalized = candidate.strip().lower()
            if normalized:
                return normalized
        return None

    candidate = _normalize(payload.get("sha256"))
    if candidate:
        return candidate
    hashes = payload.get("hashes")
    if isinstance(hashes, Mapping):
        candidate = _normalize(hashes.get("sha256"))
        if candidate:
            return candidate
    document_entry = payload.get("document")
    if isinstance(document_entry, Mapping):
        candidate = _normalize(document_entry.get("sha256"))
        if candidate:
            return candidate
        hashes = document_entry.get("hashes")
        if isinstance(hashes, Mapping):
            candidate = _normalize(hashes.get("sha256"))
            if candidate:
                return candidate
    return None


def _canonicalize_signature_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(payload)
    for key, value in list(out.items()):
        if isinstance(value, str) and (
            key == "path" or key == "document_path" or key.endswith("_path")
        ):
            normalized = value.replace("\\", "/")
            while "//" in normalized:
                normalized = normalized.replace("//", "/")
            out[key] = normalized
    return out


def _strip_signature_payload_hashes(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(payload)
    out.pop("sha256", None)
    out.pop("hashes", None)
    document = out.get("document")
    if isinstance(document, Mapping):
        document_out = dict(document)
        document_out.pop("sha256", None)
        document_out.pop("hashes", None)
        out["document"] = document_out
    return out


def _is_local_adapter_endpoint(settings: Mapping[str, Any] | None) -> bool:
    """Sprawdza, czy adapter jest skonfigurowany na połączenie lokalne."""

    if not isinstance(settings, Mapping):
        return False

    live_settings = settings.get("live_trading") if "live_trading" in settings else settings
    base_url_candidate = None
    if isinstance(live_settings, Mapping):
        candidate = live_settings.get("base_url")
        if isinstance(candidate, str):
            base_url_candidate = candidate.strip()

    if not base_url_candidate:
        return False

    try:
        parsed = urlparse(base_url_candidate)
    except Exception:
        return False

    host = (parsed.hostname or "").lower()
    if host in {"localhost", "::1"}:
        return True
    if host.startswith("127."):
        return True
    return False


def _resolve_signature_key(key_id: str, *, document_root: Path | None) -> bytes:
    if not key_id:
        raise LiveSignatureVerificationError("Plik podpisu nie zawiera identyfikatora key_id.")

    normalized = _normalize_signature_identifier(key_id)
    candidates: list[Path] = []
    if document_root is not None:
        candidates.append(document_root / "secrets" / "hmac" / f"{normalized}.key")
        if normalized != key_id:
            candidates.append(document_root / "secrets" / "hmac" / f"{key_id}.key")
    cwd_root = Path.cwd()
    candidates.append(cwd_root / "secrets" / "hmac" / f"{normalized}.key")
    if normalized != key_id:
        candidates.append(cwd_root / "secrets" / "hmac" / f"{key_id}.key")

    for candidate in candidates:
        candidate = candidate.expanduser()
        try:
            data = candidate.read_bytes()
        except FileNotFoundError:
            continue
        if not data.strip():
            raise LiveSignatureVerificationError(
                f"Plik klucza HMAC {candidate} jest pusty."  # pragma: no cover - niepoprawna konfiguracja
            )

        # Większość kluczy jest przechowywana jako tekst z końcową nową linią
        # (np. ``echo key > file``). Weryfikacja podpisów musi ignorować
        # znak końca linii, ponieważ podpisy w repozytorium są liczone bez
        # tego znakowania. Zrywamy jedynie standardowe sekwencje nowej linii,
        # zachowując ewentualne inne znaczące białe znaki w środku klucza.
        key_material = data.rstrip(b"\r\n")
        if not key_material:
            raise LiveSignatureVerificationError(
                f"Plik klucza HMAC {candidate} jest pusty."  # pragma: no cover - niepoprawna konfiguracja
            )
        return key_material

    raise LiveSignatureVerificationError(
        f"Nie znaleziono klucza HMAC dla key_id='{key_id}'. Umieść plik secrets/hmac/{normalized}.key."
    )


def _verify_live_document_signature(
    document: LiveChecklistDocumentConfig,
    *,
    document_root: Path | None,
) -> Mapping[str, Any]:
    doc_path = _resolve_live_document_path(document.path, document_root=document_root)
    if not doc_path.exists():
        raise LiveSignatureVerificationError(
            f"Dokument '{document.name}' nie istnieje w ścieżce {doc_path}."
        )

    actual_sha = _compute_file_sha256(doc_path)
    declared_sha = getattr(document, "sha256", None)
    if isinstance(declared_sha, str) and declared_sha.strip():
        if declared_sha.strip().lower() != actual_sha.lower():
            raise LiveSignatureVerificationError(
                f"Suma kontrolna dokumentu '{document.name}' nie zgadza się z deklaracją w konfiguracji."
            )

    signature_path_value = getattr(document, "signature_path", None)
    if not signature_path_value:
        raise LiveSignatureVerificationError(
            f"Dokument '{document.name}' nie posiada skonfigurowanej ścieżki podpisu."
        )

    signature_path = _resolve_live_document_path(signature_path_value, document_root=document_root)
    if not signature_path.exists():
        raise LiveSignatureVerificationError(
            f"Plik podpisu dla dokumentu '{document.name}' nie istnieje: {signature_path}."
        )

    try:
        signature_doc = json.loads(signature_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LiveSignatureVerificationError(
            f"Plik podpisu {signature_path} ma niepoprawny format JSON."
        ) from exc

    if not isinstance(signature_doc, Mapping):
        raise LiveSignatureVerificationError(
            f"Plik podpisu {signature_path} musi zawierać obiekt JSON z danymi podpisu."
        )

    payload_candidate = signature_doc.get("payload")
    if isinstance(payload_candidate, Mapping):
        payload = payload_candidate
    else:
        payload = {key: value for key, value in signature_doc.items() if key != "signature"}
    canonical_payload = _canonicalize_signature_payload(payload)

    signature_entry = signature_doc.get("signature")
    if not isinstance(signature_entry, Mapping):
        raise LiveSignatureVerificationError(
            f"Plik podpisu {signature_path} nie zawiera sekcji 'signature'."
        )

    key_id = str(signature_entry.get("key_id") or "").strip()
    key_bytes = _resolve_signature_key(key_id, document_root=document_root)
    payload_used = canonical_payload
    signature_valid = verify_hmac_signature(payload_used, signature_entry, key=key_bytes)
    if not signature_valid:
        legacy_payload = _strip_signature_payload_hashes(canonical_payload)
        if legacy_payload != canonical_payload:
            payload_used = legacy_payload
            signature_valid = verify_hmac_signature(payload_used, signature_entry, key=key_bytes)

    if not signature_valid:
        raise LiveSignatureVerificationError(
            f"Niepoprawny podpis HMAC dokumentu '{document.name}'."
        )

    payload_sha = _extract_payload_sha256(payload_used)
    if payload_sha and payload_sha != actual_sha:
        raise LiveSignatureVerificationError(
            f"Suma kontrolna w podpisie dokumentu '{document.name}' nie zgadza się z plikiem źródłowym."
        )

    normalized_name = str(getattr(document, "name", "")).strip()
    return {
        "name": normalized_name,
        "path": str(doc_path),
        "signature_path": str(signature_path),
        "key_id": key_id,
        "sha256": actual_sha,
    }


def _normalize_documents_map(
    docs: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    """Normalizuje mapę dokumentów i deduplikuje wpisy bez rozróżniania wielkości liter."""

    def _rank_doc(
        source_key: str,
        name: str,
        payload: Mapping[str, Any],
    ) -> tuple[int, int, int, tuple[tuple[str, str], ...], str]:
        score = 0
        score += 4 if payload.get("sha256") else 0
        score += 2 if payload.get("signature_path") else 0
        score += 1 if payload.get("path") else 0
        upper_count = sum(1 for char in name if char.isupper())
        stable_fields = ("name", "sha256", "signature_path", "path", "key_id")
        payload_fingerprint = tuple((field, str(payload.get(field, ""))) for field in stable_fields)
        return (score, -upper_count, len(payload), payload_fingerprint, source_key)

    merged: dict[str, tuple[str, str, Mapping[str, Any]]] = {}
    for key, payload in docs.items():
        if not isinstance(payload, Mapping):
            continue
        name = str(payload.get("name") or key).strip()
        if not name:
            continue
        normalized_payload: dict[str, Any] = dict(payload)
        normalized_payload["name"] = name
        lookup_key = name.lower()

        if lookup_key in merged:
            previous_source_key, previous_name, previous_payload = merged[lookup_key]
            if _rank_doc(str(key), name, normalized_payload) > _rank_doc(
                previous_source_key,
                previous_name,
                previous_payload,
            ):
                merged[lookup_key] = (str(key), name, normalized_payload)
            continue

        merged[lookup_key] = (str(key), name, normalized_payload)

    return dict(sorted((name, payload) for _, name, payload in merged.values()))


def _normalize_required_live_document_names(
    readiness_config: LiveReadinessChecklistConfig | Mapping[str, Any] | None,
) -> tuple[str, ...]:
    raw_required_documents = (
        readiness_config.get("required_documents")
        if isinstance(readiness_config, Mapping)
        else getattr(readiness_config, "required_documents", None)
    )
    return tuple(LiveReadinessChecklistConfig.normalize_required_documents(raw_required_documents))


def _should_include_live_document(
    *,
    document_name: str,
    required_flag: Any,
    required_names: Collection[str] | None,
) -> bool:
    normalized_name = str(document_name).strip()
    if not normalized_name:
        return False
    if required_names:
        return normalized_name.lower() in required_names
    return True if required_flag in (None, "") else bool(required_flag)


def _validate_live_signatures(
    environment: EnvironmentConfig,
    *,
    document_root: Path | None,
) -> Mapping[str, Any]:
    readiness: LiveReadinessChecklistConfig | None = getattr(environment, "live_readiness", None)
    if readiness is None:
        raise LiveSignatureVerificationError("Środowisko live nie posiada sekcji live_readiness.")

    raw_documents = (
        readiness.get("documents")
        if isinstance(readiness, Mapping)
        else getattr(readiness, "documents", None)
    )
    if isinstance(raw_documents, Mapping):
        documents_all_raw = tuple(raw_documents.values())
    else:
        documents_all_raw = tuple(raw_documents or ())

    documents_buffer: list[LiveChecklistDocumentConfig] = []
    for index, document in enumerate(documents_all_raw):
        if isinstance(document, LiveChecklistDocumentConfig):
            documents_buffer.append(document)
            continue
        if not isinstance(document, Mapping):
            raise LiveSignatureVerificationError(
                "Sekcja live_readiness.documents zawiera nieprawidłowy wpis "
                f"na pozycji {index} (typ={type(document).__name__}, oczekiwano mapy)."
            )

        try:
            parsed_document = LiveChecklistDocumentConfig(**document)
        except TypeError as exc:
            raise LiveSignatureVerificationError(
                f"Nieprawidłowy wpis w live_readiness.documents na pozycji {index}: {exc}"
            ) from exc
        documents_buffer.append(parsed_document)

    documents_all: tuple[LiveChecklistDocumentConfig, ...] = tuple(documents_buffer)
    if not documents_all:
        raise LiveSignatureVerificationError(
            "Sekcja live_readiness nie zawiera żadnych dokumentów do weryfikacji."
        )

    required_names_ordered = list(_normalize_required_live_document_names(readiness))
    required_name_lookup = {name.lower(): name for name in required_names_ordered}

    documents_by_name: dict[str, LiveChecklistDocumentConfig] = {}
    duplicate_document_names: list[str] = []
    duplicate_seen: set[str] = set()
    for document in documents_all:
        normalized_name = str(getattr(document, "name", "")).strip()
        if not normalized_name:
            continue
        key = normalized_name.lower()
        if key in documents_by_name:
            if key not in duplicate_seen:
                duplicate_document_names.append(normalized_name)
                duplicate_seen.add(key)
            continue
        documents_by_name[key] = document

    verification_results: dict[str, Mapping[str, Any]] = {}
    failures: list[str] = []
    categories_with_signature_failures: set[str] = set()
    categories_status = {"compliance": False, "risk": False, "penetration": False}
    categories_seen = {"compliance": False, "risk": False, "penetration": False}

    def _build_partial_verification() -> dict[str, Any]:
        normalized_documents = _normalize_documents_map(verification_results)
        return {
            "documents": normalized_documents,
            "documents_by_name": normalized_documents,
            "categories": dict(categories_status),
            "detected_categories": dict(categories_seen),
        }

    if duplicate_document_names:
        for duplicate_name in duplicate_document_names:
            failures.append(
                f"{duplicate_name}: zduplikowana definicja dokumentu w live_readiness.documents"
            )
        raise LiveSignatureVerificationError(
            "; ".join(failures),
            partial_verification=_build_partial_verification(),
        )
    if required_names_ordered:
        missing_required_documents = [
            required_name_lookup[name.lower()]
            for name in required_names_ordered
            if name.lower() not in documents_by_name
        ]
        if missing_required_documents:
            for missing_name in missing_required_documents:
                failures.append(
                    f"{missing_name}: brak definicji dokumentu w live_readiness.documents"
                )
            raise LiveSignatureVerificationError(
                "; ".join(failures),
                partial_verification=_build_partial_verification(),
            )
        documents_for_verification = tuple(
            documents_by_name[name.lower()] for name in required_names_ordered
        )
    else:
        documents_for_verification = tuple(
            document
            for document in documents_all
            if _should_include_live_document(
                document_name=getattr(document, "name", ""),
                required_flag=getattr(document, "required", None),
                required_names=None,
            )
        )

    resolved_root = None
    if document_root is not None:
        try:
            resolved_root = document_root.expanduser().resolve(strict=False)
        except Exception:  # pragma: no cover - defensywnie wobec nietypowych ścieżek
            resolved_root = document_root

    for document in documents_for_verification:
        categories = categorize_live_document(document)
        if not categories:
            continue
        for category in categories:
            categories_seen[category] = True

        try:
            verification = _verify_live_document_signature(
                document,
                document_root=resolved_root,
            )
        except LiveSignatureVerificationError as exc:
            failures.append(f"{document.name}: {exc}")
            for category in categories:
                categories_with_signature_failures.add(category)
            normalized_document_name = str(getattr(document, "name", "")).strip()
            if normalized_document_name:
                invalid_payload: dict[str, Any] = {
                    "name": normalized_document_name,
                    "status": "invalid",
                    "signature_valid": False,
                    "error": str(exc),
                }
                for key in (
                    "path",
                    "signature_path",
                    "sha256",
                    "required",
                    "signed",
                    "signed_at",
                ):
                    value = getattr(document, key, None)
                    if value is not None:
                        invalid_payload[key] = value
                signed_by = getattr(document, "signed_by", None)
                if signed_by:
                    invalid_payload["signed_by"] = list(signed_by)
                verification_results[normalized_document_name] = invalid_payload
            continue

        normalized_document_name = str(getattr(document, "name", "")).strip()
        verification_payload = dict(verification)
        verification_payload["name"] = normalized_document_name
        verification_results[normalized_document_name] = verification_payload
        for category in categories:
            categories_status[category] = True

    for category, seen in categories_seen.items():
        if not seen:
            failures.append(
                {
                    "compliance": "Brak podpisanego dokumentu compliance wymaganego do trybu live.",
                    "risk": "Brak podpisanego dokumentu ryzyka wymaganego do trybu live.",
                    "penetration": "Brak podpisanego raportu z testów penetracyjnych wymaganego do trybu live.",
                }[category]
            )
        elif not categories_status[category]:
            if category in categories_with_signature_failures:
                continue
            failures.append(
                {
                    "compliance": "Dokumenty compliance posiadają niepoprawny podpis HMAC.",
                    "risk": "Dokumenty ryzyka posiadają niepoprawny podpis HMAC.",
                    "penetration": "Raport penetracyjny posiada niepoprawny podpis HMAC.",
                }[category]
            )

    if failures:
        raise LiveSignatureVerificationError(
            "; ".join(failures),
            partial_verification=_build_partial_verification(),
        )

    verification_results = _normalize_documents_map(verification_results)

    return {
        "documents": verification_results,
        "categories": categories_status,
        "detected_categories": categories_seen,
        "document_root": str(resolved_root) if resolved_root is not None else None,
    }


def _filter_live_verification_documents(
    readiness_config: LiveReadinessChecklistConfig | Mapping[str, Any] | None,
    readiness_documents: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    required_names = {
        name.lower() for name in _normalize_required_live_document_names(readiness_config)
    }

    filtered_documents: list[dict[str, Any]] = []
    for entry in readiness_documents:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name", "")).strip()
        if not _should_include_live_document(
            document_name=name,
            required_flag=entry.get("required"),
            required_names=required_names,
        ):
            continue

        filtered_documents.append(dict(entry))

    return tuple(filtered_documents)


def extract_live_readiness_metadata(
    checklist: Sequence[Mapping[str, Any]] | None,
) -> Mapping[str, Any] | None:
    """Ekstrahuje szczegóły checklisty live z ustrukturyzowanych wyników."""

    if not checklist:
        return None

    for entry in checklist:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("item") != "live_checklist":
            continue

        details = entry.get("details")
        if not isinstance(details, Mapping):
            return None

        summary: dict[str, Any] = {
            "status": entry.get("status"),
        }
        if entry.get("reasons"):
            summary["reasons"] = tuple(entry.get("reasons", ()))

        checklist_info = details.get("checklist")
        if isinstance(checklist_info, Mapping):
            normalized_checklist: dict[str, Any] = {}
            for key, value in checklist_info.items():
                if key in {"signed_by", "required_documents", "reasons"}:
                    normalized_checklist[key] = tuple(value or ())
                else:
                    normalized_checklist[key] = value
            summary["checklist"] = normalized_checklist

        documents_payload: list[dict[str, Any]] = []
        documents_details = details.get("documents")
        if isinstance(documents_details, Iterable):
            for document in documents_details:
                if not isinstance(document, Mapping):
                    continue
                name = document.get("name")
                payload: dict[str, Any] = {"name": name}
                for key in (
                    "required",
                    "status",
                    "path",
                    "resolved_path",
                    "signature_path",
                    "sha256",
                    "computed_sha256",
                    "signed",
                    "signed_at",
                ):
                    if key in document:
                        payload[key] = document[key]
                if document.get("reasons"):
                    payload["reasons"] = tuple(document.get("reasons", ()))
                if document.get("signed_by"):
                    payload["signed_by"] = tuple(document.get("signed_by", ()))
                documents_payload.append(payload)

        summary["documents"] = documents_payload
        return summary

    return None


@dataclass(slots=True)
class RuntimeBootstrapConfig:
    """Konfiguracja wejściowa bootstrapu runtime."""

    config_path: Path
    secret_manager: SecretManager
    runtime_paths: RuntimePaths | None = None


@dataclass(slots=True)
class BootstrapContext:
    """Zawiera wszystkie komponenty zainicjalizowane dla danego środowiska."""

    core_config: CoreConfig
    environment: EnvironmentConfig
    runtime_paths: RuntimePaths
    credentials: ExchangeCredentials
    adapter: ExchangeAdapter
    risk_engine: ThresholdRiskEngine
    risk_repository: RiskRepository
    alert_router: DefaultAlertRouter
    alert_channels: Mapping[str, AlertChannel]
    audit_log: AlertAuditLog
    adapter_settings: Mapping[str, Any]
    decision_journal: TradingDecisionJournal | None
    risk_decision_log: RiskDecisionLog | None
    risk_profile_name: str
    license_validation: LicenseValidationResult
    license_capabilities: "LicenseCapabilities | None" = None
    capability_guard: "CapabilityGuard | None" = None
    risk_profile_config: RiskProfileConfig | Mapping[str, Any] | None = None
    risk_manager_settings: RiskManagerSettings | Mapping[str, Any] | None = None
    portfolio_decision_log: PortfolioDecisionLog | None = None
    decision_engine_config: Any | None = None
    decision_orchestrator: Any | None = None
    decision_tco_report_path: str | None = None
    decision_tco_warnings: Sequence[str] | None = None
    tco_reporter: RuntimeTCOReporter | None = None
    portfolio_governor_config: Any | None = None
    portfolio_governor: Any | None = None
    metrics_server: Any | None = None
    metrics_ui_alerts_path: Path | None = None
    metrics_jsonl_path: Path | None = None
    metrics_ui_alert_sink_active: bool = False
    metrics_service_enabled: bool | None = None
    metrics_ui_alerts_metadata: Mapping[str, Any] | None = None
    metrics_jsonl_metadata: Mapping[str, Any] | None = None
    metrics_security_warnings: tuple[str, ...] | None = None
    metrics_security_metadata: Mapping[str, Any] | None = None
    metrics_ui_alerts_settings: Mapping[str, Any] | None = None
    metrics_token_validator: ServiceTokenValidator | None = None
    risk_server: Any | None = None
    risk_snapshot_store: Any | None = None
    risk_snapshot_builder: Any | None = None
    risk_snapshot_publisher: Any | None = None
    risk_service_enabled: bool | None = None
    risk_security_metadata: Mapping[str, Any] | None = None
    risk_security_warnings: list[str] | None = None
    risk_token_validator: ServiceTokenValidator | None = None
    ai_manager: Any | None = None
    ai_models_loaded: Sequence[str] | None = None
    ai_threshold_bps: float | None = None
    ai_model_bindings: Sequence[EnvironmentAIModelConfig] | None = None
    ai_ensembles_registered: Sequence[str] | None = None
    ai_pipeline_schedules: Sequence[str] | None = None
    ai_pipeline_pending: Sequence[str] | None = None
    execution_service: Any | None = None
    live_readiness_checklist: Sequence[Mapping[str, Any]] | None = None
    live_signature_verification: Mapping[str, Any] | None = None
    exchange_health_results: Sequence[HealthCheckResult] | None = None
    _cleanup: ExitStack = field(default_factory=ExitStack, init=False, repr=False)

    def close(self) -> None:
        """Zatrzymuje zasoby uruchomione podczas budowy tego kontekstu."""

        self._cleanup.close()


def bootstrap_environment(
    environment_name: str,
    *,
    config_path: str | Path,
    secret_manager: SecretManager,
    adapter_factories: Mapping[str, ExchangeAdapterFactory] | None = None,
    risk_profile_name: str | None = None,
    core_config: CoreConfig | None = None,
    runtime_paths: RuntimePaths | None = None,
) -> BootstrapContext:
    """Tworzy kompletny kontekst uruchomieniowy dla wskazanego środowiska."""
    with ExitStack() as cleanup:
        context = _bootstrap_environment(
            environment_name,
            config_path=config_path,
            secret_manager=secret_manager,
            adapter_factories=adapter_factories,
            risk_profile_name=risk_profile_name,
            core_config=core_config,
            runtime_paths=runtime_paths,
            cleanup=cleanup,
        )
        context._cleanup = cleanup.pop_all()
    return context


def _stop_bootstrap_component(component: Any) -> None:
    stop = getattr(component, "stop", None)
    if callable(stop):
        try:
            stop()
        except Exception:
            _LOGGER.exception("Nie udało się zatrzymać komponentu po błędzie bootstrapu")


def _start_bootstrap_component(component: Any, cleanup: ExitStack) -> None:
    try:
        component.start()
    except BaseException:
        _stop_bootstrap_component(component)
        raise
    cleanup.callback(_stop_bootstrap_component, component)


def _verify_explicit_offline_license(
    license_result: LicenseValidationResult | None,
) -> CapabilityGuard | None:
    offline_path = os.environ.get("BOT_CORE_LICENSE_PATH")
    offline_key = os.environ.get("BOT_CORE_LICENSE_PUBLIC_KEY")
    if offline_path is None and offline_key is None:
        return None
    if not (offline_path and offline_path.strip() and offline_key and offline_key.strip()):
        raise RuntimeError(
            "Licencja offline wymaga niepustych BOT_CORE_LICENSE_PATH i BOT_CORE_LICENSE_PUBLIC_KEY."
        )
    if license_result is None:
        raise RuntimeError("Brak wyniku bazowej walidacji licencji przed weryfikacją offline.")

    try:
        service = LicenseService(verify_key_hex=offline_key)
        snapshot = service.load_from_file(offline_path, expected_hwid=license_result.fingerprint)
        capabilities = snapshot.capabilities
    except FileNotFoundError as exc:
        raise RuntimeError("Nie znaleziono pliku licencji offline.") from exc
    except LicenseServiceError:
        raise
    except Exception as exc:
        raise RuntimeError("Nie udało się zweryfikować licencji offline.") from exc

    if capabilities.trial.enabled and not capabilities.is_trial_active():
        raise RuntimeError("Licencja offline trial wygasła.")

    from bot_core.security.guards import CapabilityGuard

    try:
        guard = build_capability_guard(capabilities)
    except Exception as exc:
        raise RuntimeError("Nie udało się utworzyć CapabilityGuard licencji offline.") from exc
    if not isinstance(guard, CapabilityGuard) or guard.capabilities is not capabilities:
        raise RuntimeError(
            "CapabilityGuard licencji offline nie egzekwuje zweryfikowanych uprawnień."
        )

    license_result.capabilities = capabilities
    license_result.capability_guard = guard
    enabled_modules = sorted(name for name, enabled in capabilities.modules.items() if enabled)
    _LOGGER.info(
        "Załadowano licencję offline (edition=%s, modules=%s)",
        capabilities.edition,
        ",".join(enabled_modules) or "brak",
    )
    return guard


def _bootstrap_environment(
    environment_name: str,
    *,
    config_path: str | Path,
    secret_manager: SecretManager,
    adapter_factories: Mapping[str, ExchangeAdapterFactory] | None = None,
    risk_profile_name: str | None = None,
    core_config: CoreConfig | None = None,
    runtime_paths: RuntimePaths | None = None,
    cleanup: ExitStack,
) -> BootstrapContext:
    from bot_core.config.validation import assert_core_config_valid

    bootstrap_config = prepare_runtime_bootstrap_config(
        config_path=config_path,
        secret_manager=secret_manager,
        runtime_paths=runtime_paths,
    )

    config_path_obj = bootstrap_config.config_path
    secret_manager = bootstrap_config.secret_manager
    runtime_paths = bootstrap_config.runtime_paths

    _enforce_installation_hardware()
    if core_config is None:
        core_config = load_core_config(config_path_obj)
    validation = assert_core_config_valid(core_config)
    for warning in validation.warnings:
        _LOGGER.warning("Walidacja konfiguracji: %s", warning)

    license_config = getattr(core_config, "license", None)
    if not isinstance(license_config, LicenseValidationConfig):
        license_config = LicenseValidationConfig()

    if environment_name not in core_config.environments:
        raise KeyError(f"Środowisko '{environment_name}' nie istnieje w konfiguracji")

    environment = core_config.environments[environment_name]
    runtime_paths = runtime_paths or RuntimePaths.from_environment(environment)
    offline_mode = bool(getattr(environment, "offline_mode", False))
    env_type_raw = getattr(environment, "environment", Environment.LIVE)
    try:
        env_enum = (
            env_type_raw if isinstance(env_type_raw, Environment) else Environment(env_type_raw)
        )
    except ValueError:  # pragma: no cover - niestandardowe środowisko
        env_enum = Environment.LIVE
    if offline_mode:
        _LOGGER.info(
            "Środowisko %s działa w trybie offline – pomijam komponenty wymagające sieci.",
            environment.name,
        )
    selected_profile = risk_profile_name or environment.risk_profile

    skip_license_validation = not (
        getattr(license_config, "license_keys_path", None)
        and getattr(license_config, "fingerprint_keys_path", None)
    )
    license_result: LicenseValidationResult | None = None

    if skip_license_validation:
        license_path_value = getattr(license_config, "license_path", None) or ""
        license_result = LicenseValidationResult(
            status="skipped",
            fingerprint=None,
            license_path=Path(license_path_value).expanduser(),
            issued_at=None,
            expires_at=None,
            fingerprint_source=None,
            profile=None,
            issuer=None,
            schema=None,
            schema_version=None,
            license_id=None,
            revocation_list_path=None,
            revocation_status="skipped",
            revocation_reason=None,
            revocation_revoked_at=None,
            revocation_generated_at=None,
            revocation_checked=False,
            revocation_signature_key=None,
            errors=[],
            warnings=[
                make_warning(
                    "license.validation_skipped",
                    "Pominięto weryfikację licencji OEM – brak konfiguracji kluczy HMAC.",
                )
            ],
            payload=None,
            license_signature_key=None,
            fingerprint_signature_key=None,
        )
        _LOGGER.warning(
            "Pominięto weryfikację licencji OEM – brak konfiguracji license_keys_path/fingerprint_keys_path."
        )
    else:
        try:
            license_result = validate_license_from_config(license_config)
        except LicenseValidationError as exc:
            context = (
                exc.result.to_context()
                if exc.result
                else {
                    "status": "invalid",
                    "license_path": str(Path(license_config.license_path).expanduser()),
                }
            )
            emit_alert(
                "Weryfikacja licencji OEM zakończona błędem – zatrzymuję kontroler.",
                severity=AlertSeverity.CRITICAL,
                source="security.license",
                context=context,
                exception=exc,
            )
            _LOGGER.critical("Weryfikacja licencji OEM nie powiodła się: %s", exc)
            raise RuntimeError(str(exc)) from exc

    if license_result is not None:
        if license_result.warnings:
            for warning in license_result.warnings:
                text = warning.message if hasattr(warning, "message") else str(warning)
                _LOGGER.warning("Weryfikacja licencji: %s", text)
        _LOGGER.info(
            "Licencja OEM zweryfikowana (id=%s, fingerprint=%s, wygasa=%s, revocation=%s)",
            license_result.license_id or "brak",
            license_result.fingerprint,
            license_result.expires_at or "brak informacji",
            license_result.revocation_status or "n/a",
        )
        emit_alert(
            "Licencja OEM zweryfikowana pomyślnie."
            if not license_result.warnings
            else "Licencja OEM zweryfikowana z ostrzeżeniami.",
            severity=AlertSeverity.WARNING if license_result.warnings else AlertSeverity.INFO,
            source="security.license",
            context=license_result.to_context(),
        )

    capability_guard = _verify_explicit_offline_license(license_result)

    risk_profile_config = _resolve_risk_profile(core_config.risk_profiles, selected_profile)
    try:
        risk_manager_settings = derive_risk_manager_settings(
            risk_profile_config,
            profile_name=selected_profile,
        )
    except Exception:  # pragma: no cover - defensywne logowanie
        risk_manager_settings = None
        _LOGGER.debug(
            "Nie udało się wyprowadzić ustawień menedżera ryzyka z profilu %s",
            selected_profile,
            exc_info=True,
        )

    risk_repository_path = runtime_paths.data_cache_root / "risk_state"
    risk_repository = FileRiskRepository(risk_repository_path)
    risk_decision_log = _build_risk_decision_log(core_config, environment, runtime_paths)
    risk_engine = ThresholdRiskEngine(
        repository=risk_repository,
        decision_log=risk_decision_log,
    )
    decision_engine_config = getattr(core_config, "decision_engine", None)
    portfolio_governor_config = getattr(core_config, "portfolio_governor", None)
    decision_orchestrator: Any | None = None
    decision_tco_report_path: str | None = None
    decision_tco_warnings: list[str] = []
    tco_reporter: RuntimeTCOReporter | None = None
    portfolio_governor: Any | None = None
    ai_manager_instance: Any | None = None
    ai_models_loaded: list[str] = []
    ai_model_bindings: Sequence[EnvironmentAIModelConfig] | None = None
    ai_threshold_bps: float | None = None
    environment_ai: EnvironmentAIConfig | None = getattr(environment, "ai", None)
    ai_ensembles_registered: list[str] = []
    ai_pipeline_schedules: list[str] = []
    ai_pipeline_pending: list[str] = []
    if portfolio_governor_config and PortfolioGovernor is not None:
        try:
            portfolio_governor = PortfolioGovernor(portfolio_governor_config)
        except Exception:  # pragma: no cover - diagnostyka inicjalizacji
            portfolio_governor = None
            _LOGGER.exception("Nie udało się zainicjalizować PortfolioGovernora")
    elif portfolio_governor_config:
        _LOGGER.debug(
            "Konfiguracja portfolio_governor jest dostępna, ale moduł nie został załadowany"
        )
    tco_config = getattr(decision_engine_config, "tco", None)

    if tco_config is not None:
        reporter = _initialize_runtime_tco_reporter(
            tco_config,
            environment=environment,
            risk_profile=selected_profile,
            runtime_paths=runtime_paths,
        )
        if reporter is not None:
            tco_reporter = reporter

    orchestrator_cls: Any | None = DecisionOrchestrator
    if decision_engine_config and orchestrator_cls is None:
        try:  # pragma: no cover - środowiska z odchudzonym bot_core.decision
            from bot_core.decision.orchestrator import (  # type: ignore
                DecisionOrchestrator as _DecisionOrchestrator,
            )
        except Exception:  # pragma: no cover - brak pełnego modułu decision
            orchestrator_cls = None
        else:
            orchestrator_cls = _DecisionOrchestrator

    if decision_engine_config and orchestrator_cls is not None:
        try:
            decision_orchestrator = orchestrator_cls(
                decision_engine_config, capability_guard=capability_guard
            )
        except Exception:  # pragma: no cover - diagnostyka inicjalizacji
            decision_orchestrator = None
            _LOGGER.exception("Nie udało się zainicjalizować DecisionOrchestratora")
        else:
            try:
                risk_engine.attach_decision_orchestrator(decision_orchestrator)
            except Exception:  # pragma: no cover - diagnostyka integracji
                decision_orchestrator = None
                _LOGGER.exception("Nie udało się podłączyć DecisionOrchestratora do silnika ryzyka")
            else:
                report_path, warnings = _load_initial_tco_costs(
                    decision_engine_config,
                    decision_orchestrator,
                    portfolio_governor,
                )
                if report_path is not None:
                    decision_tco_report_path = report_path
                if warnings:
                    decision_tco_warnings.extend(str(entry) for entry in warnings)
    elif portfolio_governor is not None and decision_engine_config:
        _, warnings = _load_initial_tco_costs(
            decision_engine_config,
            None,
            portfolio_governor,
        )
        if warnings:
            decision_tco_warnings.extend(str(entry) for entry in warnings)

    if isinstance(environment_ai, EnvironmentAIConfig) and environment_ai.enabled:
        ai_model_bindings = environment_ai.models
        ai_threshold_bps = float(environment_ai.threshold_bps)
        manager_cls = _resolve_ai_manager_class()
        if manager_cls is None:
            _LOGGER.warning(
                "Sekcja environment.ai została zignorowana: moduł bot_core.ai.manager nie jest dostępny"
            )
        else:
            model_dir_value = environment_ai.model_dir
            model_dir_path = (
                Path(model_dir_value).expanduser()
                if model_dir_value
                else runtime_paths.data_cache_root / "models" / "ai_manager"
            )
            try:
                model_dir_path.mkdir(parents=True, exist_ok=True)
            except Exception:  # pragma: no cover - brak uprawnień nie powinien zatrzymać bootstrapu
                _LOGGER.debug(
                    "Nie udało się utworzyć katalogu modeli AI %s", model_dir_path, exc_info=True
                )
            try:
                ai_manager_instance = manager_cls(
                    ai_threshold_bps=ai_threshold_bps,
                    model_dir=model_dir_path,
                    capability_guard=capability_guard,
                )
            except Exception:  # pragma: no cover - diagnostyka inicjalizacji
                ai_manager_instance = None
                _LOGGER.exception("Nie udało się zainicjalizować AIManagera")
            else:
                ai_model_bindings = environment_ai.models
                for binding in environment_ai.models:
                    model_name = f"{binding.symbol}:{binding.model_type}"
                    try:
                        asyncio.run(
                            ai_manager_instance.import_model(
                                binding.symbol,
                                binding.model_type,
                                binding.path,
                            )
                        )
                    except FileNotFoundError:
                        _LOGGER.warning(
                            "Model AI %s nie został znaleziony pod ścieżką %s",
                            model_name,
                            binding.path,
                        )
                    except Exception:  # pragma: no cover - logujemy i kontynuujemy bootstrap
                        _LOGGER.exception("Nie udało się załadować modelu AI %s", model_name)
                    else:
                        ai_models_loaded.append(model_name)
                for preload_entry in environment_ai.preload:
                    if preload_entry not in ai_models_loaded:
                        ai_models_loaded.append(preload_entry)

                if environment_ai.ensembles:
                    for ensemble in environment_ai.ensembles:
                        try:
                            weights = (
                                tuple(float(value) for value in ensemble.weights)
                                if ensemble.weights is not None
                                else None
                            )
                            ai_manager_instance.register_ensemble(
                                ensemble.name,
                                ensemble.components,
                                aggregation=ensemble.aggregation,
                                weights=weights,
                                override=False,
                            )
                        except Exception:
                            _LOGGER.exception(
                                "Nie udało się zarejestrować zespołu modeli %s",
                                ensemble.name,
                            )
                        else:
                            ai_ensembles_registered.append(ensemble.name)

                if environment_ai.pipeline_schedules:
                    for schedule in environment_ai.pipeline_schedules:
                        try:
                            df_provider = _load_callable_from_path(schedule.data_source)
                        except Exception:
                            _LOGGER.exception(
                                "Nie udało się załadować źródła danych pipeline'u %s (%s)",
                                schedule.symbol,
                                schedule.data_source,
                            )
                            continue
                        baseline_provider: Callable[..., Any] | None = None
                        if schedule.baseline_source:
                            try:
                                baseline_provider = _load_callable_from_path(
                                    schedule.baseline_source
                                )
                            except Exception:
                                _LOGGER.exception(
                                    "Nie udało się załadować bazowego źródła danych %s (%s)",
                                    schedule.symbol,
                                    schedule.baseline_source,
                                )
                                continue
                        on_result: Callable[..., Any] | None = None
                        if schedule.result_callback:
                            try:
                                on_result = _load_callable_from_path(schedule.result_callback)
                            except Exception:
                                _LOGGER.exception(
                                    "Nie udało się załadować callbacku wynikowego %s (%s)",
                                    schedule.symbol,
                                    schedule.result_callback,
                                )
                                continue
                        try:
                            schedule_obj = ai_manager_instance.schedule_pipeline(
                                schedule.symbol,
                                df_provider,
                                schedule.model_types,
                                interval_seconds=schedule.interval_seconds,
                                seq_len=schedule.seq_len,
                                folds=schedule.folds,
                                baseline_provider=baseline_provider,
                                on_result=on_result,
                            )
                        except RuntimeError as exc:
                            if "no running event loop" in str(exc).lower():
                                _LOGGER.warning(
                                    "Harmonogram pipeline'u %s nie został uruchomiony: brak aktywnej pętli zdarzeń",
                                    schedule.symbol,
                                )
                                ai_pipeline_pending.append(schedule.symbol)
                            else:
                                _LOGGER.exception(
                                    "Nie udało się zaplanować pipeline'u %s",
                                    schedule.symbol,
                                )
                            continue
                        except Exception:
                            _LOGGER.exception(
                                "Nie udało się zaplanować pipeline'u %s",
                                schedule.symbol,
                            )
                            continue
                        registered_symbol = getattr(schedule_obj, "symbol", schedule.symbol)
                        cancel = getattr(ai_manager_instance, "cancel_pipeline_schedule", None)
                        if callable(cancel):
                            cleanup.callback(cancel, registered_symbol)
                        ai_pipeline_schedules.append(str(registered_symbol))

    profile = build_risk_profile_from_config(risk_profile_config)
    risk_engine.register_profile(profile)
    # Aktualizujemy konfigurację środowiska, aby dalsze komponenty znały aktywny profil.
    try:
        environment.risk_profile = selected_profile
    except Exception:  # pragma: no cover - defensywnie w razie zmian modelu
        _LOGGER.debug("Nie można nadpisać risk_profile w konfiguracji środowiska", exc_info=True)

    credentials = secret_manager.load_exchange_credentials(
        environment.keychain_key,
        expected_environment=environment.environment,
        purpose=environment.credential_purpose,
        required_permissions=environment.required_permissions,
        forbidden_permissions=environment.forbidden_permissions,
    )

    factories = dict(_DEFAULT_ADAPTERS)
    env_factories = getattr(environment, "adapter_factories", None)
    if env_factories:
        _apply_adapter_factory_specs(
            factories,
            env_factories,
            source=f"konfiguracji środowiska '{environment.name}'",
            require_override=True,
        )
    if adapter_factories:
        _apply_adapter_factory_specs(
            factories,
            adapter_factories,
            source="parametrze 'adapter_factories'",
            require_override=False,
        )
    adapter = _instantiate_adapter(
        environment.exchange,
        credentials,
        factories,
        env_enum,
        settings=environment.adapter_settings,
        offline_mode=offline_mode,
        capability_guard=capability_guard,
    )
    adapter.configure_network(ip_allowlist=environment.ip_allowlist or None)

    health_results: Sequence[HealthCheckResult] | None = None
    network_tests_allowed = str(os.environ.get("ALLOW_NETWORK_TESTS", "")).lower() in (
        "1",
        "true",
        "yes",
    )
    adapter_is_local = _is_local_adapter_endpoint(getattr(environment, "adapter_settings", None))
    # Adapter loopback jest zawsze lokalny – może nie mieć jawnego base_url w konfiguracji,
    # ale komunikuje się wyłącznie z serwerem HTTP działającym na localhost.
    if isinstance(adapter, LoopbackExchangeAdapter):
        adapter_is_local = True
    # Środowiska loopback/testnet korzystają z lokalnego serwera HTTP nawet jeśli
    # konfiguracja adaptera nie zawiera jawnego `base_url` w `adapter_settings`.
    # W takich przypadkach rozpoznajemy je po nazwie giełdy, żeby health-check
    # mógł wykonać zapytania `/account` i inne lokalne sondy mimo globalnej
    # blokady sieci w testach (ALLOW_NETWORK_TESTS unset).
    if not adapter_is_local:
        exchange_name = str(getattr(environment, "exchange", "")).lower()
        if "loopback" in exchange_name:
            _LOGGER.debug(
                "Traktuję giełdę %s jako lokalną (loopback_*); health-check będzie wykonywany mimo ALLOW_NETWORK_TESTS.",
                environment.exchange,
            )
            adapter_is_local = True
    if not offline_mode and not (network_tests_allowed or adapter_is_local):
        _LOGGER.warning(
            "Pominięto health-check giełdy %s – testy sieci zablokowane (ALLOW_NETWORK_TESTS unset).",
            environment.exchange,
        )
    elif not offline_mode:
        try:
            checks = build_standard_health_checks(adapter)
            monitor = HealthMonitor(checks)
            health_results = monitor.run()
            if health_results:
                for result in health_results:
                    if "External network access is blocked during tests" in str(
                        getattr(result, "details", "")
                    ):
                        _LOGGER.warning(
                            "Health-check giełdy %s pominięty: blokada dostępu do sieci w środowisku testowym.",
                            environment.exchange,
                        )
                        health_results = None
                        break
        except Exception as exc:
            message = str(exc)
            if "External network access is blocked during tests" in message:
                _LOGGER.warning(
                    "Health-check giełdy %s pominięty: blokada dostępu do sieci w środowisku testowym.",
                    environment.exchange,
                    exc_info=True,
                )
            else:
                _LOGGER.error(
                    "Health-check giełdy %s nie powiódł się", environment.exchange, exc_info=True
                )
                raise RuntimeError(
                    f"Health-check giełdy {environment.exchange} zakończył się błędem"
                ) from exc
        except BaseExceptionGroup as exc:  # pragma: no cover - kompatybilność z anyio
            message = str(exc)
            if "External network access is blocked during tests" in message:
                _LOGGER.warning(
                    "Health-check giełdy %s pominięty: blokada dostępu do sieci w środowisku testowym.",
                    environment.exchange,
                    exc_info=True,
                )
                health_results = None
            else:
                raise
    if health_results is not None:
        overall = HealthMonitor.overall_status(health_results)
        if overall is HealthStatus.UNAVAILABLE:
            blocked = any(
                "External network access is blocked during tests"
                in str(getattr(result, "details", ""))
                for result in health_results
            )
            if blocked:
                _LOGGER.warning(
                    "Health-check giełdy %s oznaczony jako UNAVAILABLE z powodu blokady sieci testowej – kontynuuję w trybie zdegradowanym.",
                    environment.exchange,
                )
                health_results = None
                overall = None
        if health_results is None:
            overall = None
        if overall is HealthStatus.UNAVAILABLE:
            if env_enum is Environment.LIVE:
                raise RuntimeError(
                    f"Giełda {environment.exchange} jest niedostępna – przerwano bootstrap."
                )

            _LOGGER.warning(
                "Health-check giełdy %s zakończony w stanie UNAVAILABLE, ale środowisko=%s – kontynuuję w trybie zdegradowanym.",
                environment.exchange,
                env_enum.value,
            )
        if overall is HealthStatus.DEGRADED and health_results is not None:
            _LOGGER.warning(
                "Health-check giełdy %s zakończony w stanie DEGRADED: %s",
                environment.exchange,
                [result.details for result in health_results],
            )

    alert_channels, alert_router, audit_log = build_alert_channels(
        core_config=core_config,
        environment=environment,
        secret_manager=secret_manager,
        runtime_paths=runtime_paths,
        capability_guard=capability_guard,
    )
    setter = getattr(adapter, "set_alert_router", None)
    if callable(setter):
        try:
            setter(alert_router)
        except Exception:  # pragma: no cover - konfiguracja alertów nie może zatrzymać bootstrapa
            _LOGGER.exception("Nie udało się podpiąć AlertRouter do adaptera %s", adapter.name)

    decision_journal = _build_decision_journal(environment, runtime_paths)
    portfolio_decision_log = _build_portfolio_decision_log(core_config, environment, runtime_paths)

    # --- MetricsService (opcjonalny, kompatybilny z różnymi sygnaturami funkcji) ---
    metrics_server: Any | None = None
    metrics_sinks: list[Any] = []
    metrics_ui_alert_path: Path | None = None
    metrics_jsonl_path: Path | None = None
    metrics_ui_alert_sink_active = False
    metrics_service_enabled: bool | None = None
    metrics_ui_alerts_metadata: Mapping[str, Any] | None = None
    metrics_jsonl_metadata: Mapping[str, Any] | None = None
    metrics_ui_alerts_settings: Mapping[str, Any] | None = None
    metrics_risk_profiles_file: Mapping[str, Any] | None = None
    metrics_security_warnings: list[str] = []
    metrics_security_payload: dict[str, object] = {}
    metrics_auth_metadata: Mapping[str, Any] | None = None
    metrics_tls_enabled: bool | None = None
    metrics_token_validator: ServiceTokenValidator | None = None
    risk_server: Any | None = None
    risk_snapshot_store: Any | None = None
    risk_snapshot_builder: Any | None = None
    risk_snapshot_publisher: Any | None = None
    risk_metrics_exporter: Any | None = None
    risk_service_enabled: bool | None = None
    risk_security_payload: dict[str, object] = {}
    risk_security_warnings: list[str] = []
    risk_auth_metadata: Mapping[str, Any] | None = None
    risk_tls_enabled: bool | None = None
    risk_tls_configured = False
    risk_token_validator: ServiceTokenValidator | None = None

    if RiskSnapshotBuilder is not None:
        try:
            risk_snapshot_builder = RiskSnapshotBuilder(risk_engine)
        except Exception:  # pragma: no cover - nie blokujemy bootstrapu
            risk_snapshot_builder = None
            _LOGGER.debug("Nie udało się zainicjalizować RiskSnapshotBuilder", exc_info=True)
    if risk_snapshot_builder is not None and RiskMetricsExporter is not None:
        try:
            risk_metrics_exporter = RiskMetricsExporter(
                get_global_metrics_registry(),
                environment=environment.environment.value,
                stage=environment_name,
            )
            try:
                for profile_name in risk_snapshot_builder.profile_names():
                    snapshot = risk_snapshot_builder.build(profile_name)
                    if snapshot is not None:
                        risk_metrics_exporter(snapshot)
            except Exception:  # pragma: no cover - diagnostyka snapshotów startowych
                _LOGGER.debug("Nie udało się wygenerować początkowych metryk ryzyka", exc_info=True)
        except Exception:  # pragma: no cover - eksporter jest opcjonalny
            risk_metrics_exporter = None
            _LOGGER.debug("Nie udało się zainicjalizować eksportera metryk ryzyka", exc_info=True)
    metrics_config = getattr(core_config, "metrics_service", None)
    if metrics_config is not None:
        metrics_service_enabled = bool(getattr(metrics_config, "enabled", True))
        if capability_guard is not None and metrics_service_enabled:
            capability_guard.require_module(
                "observability_ui",
                message=(
                    "Moduł Observability UI jest wymagany do uruchomienia serwisu telemetrii UI."
                ),
            )
        if offline_mode and metrics_service_enabled:
            _LOGGER.info(
                "Tryb offline: pomijam uruchomienie MetricsService w środowisku %s.",
                environment.name,
            )
            metrics_service_enabled = False
        tls_config = getattr(metrics_config, "tls", None)
        if tls_config is not None:
            from bot_core.security import tls_audit as _tls_audit

            tls_report = _tls_audit.audit_tls_entry(
                tls_config,
                role_prefix="metrics_tls",
                env=os.environ,
            )
            metrics_tls_enabled = bool(tls_report.get("enabled"))
            metrics_security_payload["tls"] = tls_report
            if tls_report.get("warnings"):
                metrics_security_warnings.extend(
                    str(item) for item in tls_report.get("warnings", ())
                )
            if tls_report.get("errors"):
                metrics_security_warnings.extend(str(item) for item in tls_report.get("errors", ()))
        else:
            metrics_tls_enabled = False
        token_value = _config_value(metrics_config, "auth_token", "token")
        token_str = str(token_value).strip() if token_value else ""
        token_env_name = _config_value(metrics_config, "auth_token_env")
        token_env_present = bool(token_env_name and os.environ.get(str(token_env_name)))
        token_file_entry = _config_value(metrics_config, "auth_token_file")
        token_file_exists = False
        token_file_permissions: str | None = None
        token_file_over_permissive = False
        if token_file_entry:
            try:
                token_file_path = Path(str(token_file_entry)).expanduser()
            except (OSError, TypeError, ValueError):
                pass
            else:
                try:
                    token_file_exists = token_file_path.is_file()
                except OSError:
                    token_file_exists = False
                if token_file_exists:
                    try:
                        token_file_meta = file_reference_metadata(token_file_path, role="token")
                        mode_octal = token_file_meta.get("mode_octal")
                        if isinstance(mode_octal, str):
                            file_mode = int(mode_octal, 8)
                            token_file_permissions = f"0o{file_mode:03o}"
                            if file_mode & 0o077:
                                token_file_over_permissive = True
                                metrics_security_warnings.append(
                                    (
                                        "Plik tokenu MetricsService ma zbyt szerokie uprawnienia "
                                        f"({token_file_permissions}); ustaw 0o600."
                                    )
                                )
                    except OSError:
                        token_file_permissions = None
        rbac_entries = tuple(getattr(metrics_config, "rbac_tokens", ()) or ())
        if rbac_entries:
            try:
                metrics_token_validator = build_service_token_validator(
                    rbac_entries,
                    default_scope="metrics.read",
                )
            except Exception:  # pragma: no cover - diagnostyka konfiguracji
                _LOGGER.exception("Nie udało się zbudować walidatora RBAC dla MetricsService")
                metrics_token_validator = None
                metrics_service_enabled = False
                metrics_security_warnings.append(
                    "Nie udało się zainicjalizować walidatora RBAC MetricsService"
                )
            else:
                metrics_security_payload["rbac_tokens"] = metrics_token_validator.metadata()
        token_configured = (
            bool(token_str)
            or token_env_present
            or token_file_exists
            or bool(metrics_token_validator)
        )
        metrics_auth_metadata = {
            "token_configured": token_configured,
        }
        if token_str:
            metrics_auth_metadata["token_length"] = len(token_str)
        if token_env_name:
            metrics_auth_metadata["token_env"] = str(token_env_name)
            metrics_auth_metadata["token_env_present"] = token_env_present
            if not token_env_present:
                metrics_security_warnings.append(
                    (
                        "Zmienna środowiskowa tokenu MetricsService nie jest ustawiona "
                        "(runtime.metrics_service.auth_token_env)."
                    )
                )
        if token_file_entry:
            metrics_auth_metadata["token_file"] = str(token_file_entry)
            metrics_auth_metadata["token_file_exists"] = token_file_exists
            if token_file_permissions:
                metrics_auth_metadata["token_file_permissions"] = token_file_permissions
            if not token_file_exists:
                metrics_security_warnings.append(
                    (
                        "Wskazany plik statycznego tokenu MetricsService nie istnieje "
                        "(runtime.metrics_service.auth_token_file)."
                    )
                )
        if metrics_token_validator is not None:
            validator_meta = metrics_token_validator.metadata()
            metrics_auth_metadata["rbac_tokens"] = validator_meta.get("tokens", [])
            metrics_auth_metadata["default_scope"] = validator_meta.get("default_scope")
        metrics_security_payload["auth"] = metrics_auth_metadata
        profiles_file_value = getattr(metrics_config, "ui_alerts_risk_profiles_file", None)
        if profiles_file_value:
            normalized_file = Path(profiles_file_value).expanduser()
            try:
                normalized_file = normalized_file.resolve(strict=False)
            except Exception:  # pragma: no cover - diagnostyka pomocnicza
                normalized_file = normalized_file.absolute()
            if load_risk_profiles_with_metadata is None:  # type: ignore[truthy-bool]
                metrics_risk_profiles_file = {
                    "path": str(normalized_file),
                    "warning": "risk_profile_loader_unavailable",
                }
            else:
                try:
                    _, metrics_risk_profiles_file = load_risk_profiles_with_metadata(  # type: ignore[misc]
                        str(normalized_file),
                        origin_label=f"metrics_service_config:{normalized_file}",
                    )
                except Exception:  # pragma: no cover - diagnostyka konfiguracji
                    _LOGGER.exception(
                        "Nie udało się wczytać profili ryzyka telemetrii z %s", normalized_file
                    )
                    raise
        jsonl_candidate = getattr(metrics_config, "jsonl_path", None)
        if jsonl_candidate:
            try:
                metrics_jsonl_path = Path(jsonl_candidate).expanduser()
            except Exception:  # pragma: no cover - diagnostyka pomocnicza
                _LOGGER.debug("Nie udało się znormalizować ścieżki JSONL telemetrii", exc_info=True)
                metrics_jsonl_path = Path(str(jsonl_candidate))
            try:
                metrics_jsonl_metadata = file_reference_metadata(metrics_jsonl_path, role="jsonl")
            except Exception:  # pragma: no cover - diagnostyka pomocnicza
                _LOGGER.debug("Nie udało się zebrać metadanych JSONL telemetrii", exc_info=True)
            else:
                metrics_security_payload["metrics_jsonl"] = metrics_jsonl_metadata
    if UiTelemetryAlertSink is not None:
        try:
            base_dir_value = getattr(core_config, "source_directory", None)
            base_dir: Path | None = None
            if base_dir_value:
                try:
                    base_dir = Path(base_dir_value).expanduser()
                except Exception:  # pragma: no cover - diagnostyka pomocnicza
                    _LOGGER.debug(
                        "Nie udało się znormalizować katalogu konfiguracji: %s",
                        base_dir_value,
                        exc_info=True,
                    )
            default_path = DEFAULT_UI_ALERTS_JSONL_PATH.expanduser()
            if not default_path.is_absolute():
                try:
                    default_path = default_path.resolve(strict=False)
                except Exception:  # pragma: no cover - zachowujemy przybliżenie
                    default_path = default_path.absolute()

            configured_path = None
            if metrics_config and metrics_config.ui_alerts_jsonl_path:
                configured_path = Path(metrics_config.ui_alerts_jsonl_path).expanduser()
                if base_dir is not None and not configured_path.is_absolute():
                    try:
                        configured_path = (base_dir / configured_path).resolve(strict=False)
                    except Exception:  # pragma: no cover - zachowujemy przybliżenie
                        configured_path = (base_dir / configured_path).absolute()
            telemetry_log = configured_path or default_path

            # --- Risk profile resolver (opcjonalny) ---
            risk_profile_meta: Mapping[str, Any] | None = None
            resolver: "MetricsRiskProfileResolver" | None = None
            if metrics_config is not None and getattr(
                metrics_config, "ui_alerts_risk_profile", None
            ):
                normalized_profile = str(metrics_config.ui_alerts_risk_profile).strip().lower()
                if MetricsRiskProfileResolver is None:
                    risk_profile_meta = {
                        "name": normalized_profile,
                        "warning": "resolver_unavailable",
                    }
                else:
                    try:
                        resolver = MetricsRiskProfileResolver(normalized_profile, metrics_config)
                    except KeyError:
                        risk_profile_meta = {"name": normalized_profile, "error": "unknown_profile"}
                        _LOGGER.warning(
                            "Nieznany profil ryzyka telemetrii UI w bootstrapie: %s",
                            normalized_profile,
                        )
                    except Exception:  # pragma: no cover - diagnostyka
                        risk_profile_meta = {"name": normalized_profile}
                        _LOGGER.exception(
                            "Nie udało się zastosować profilu ryzyka %s w bootstrapie",
                            normalized_profile,
                        )

            def _resolve_metrics_value(field_name: str, default: Any) -> Any:
                if metrics_config is None:
                    return default
                value = getattr(metrics_config, field_name, default)
                if resolver is not None:
                    value = resolver.override(field_name, value)
                return value

            # Tryby zdarzeń
            reduce_mode = "enable"
            overlay_mode = "enable"
            jank_mode = "disable"
            performance_mode = "disable"

            reduce_candidate = _resolve_metrics_value("reduce_motion_mode", None)
            if reduce_candidate is not None:
                candidate = str(reduce_candidate).lower()
                if candidate in {"enable", "jsonl", "disable"}:
                    reduce_mode = candidate
            elif metrics_config is not None:
                reduce_mode = (
                    "enable"
                    if bool(_resolve_metrics_value("reduce_motion_alerts", True))
                    else "disable"
                )

            overlay_candidate = _resolve_metrics_value("overlay_alert_mode", None)
            if overlay_candidate is not None:
                candidate = str(overlay_candidate).lower()
                if candidate in {"enable", "jsonl", "disable"}:
                    overlay_mode = candidate
            elif metrics_config is not None:
                overlay_mode = (
                    "enable" if bool(_resolve_metrics_value("overlay_alerts", True)) else "disable"
                )

            jank_candidate = _resolve_metrics_value("jank_alert_mode", None)
            if jank_candidate is not None:
                candidate = str(jank_candidate).lower()
                if candidate in {"enable", "jsonl", "disable"}:
                    jank_mode = candidate
            elif metrics_config is not None:
                jank_mode = (
                    "enable" if bool(_resolve_metrics_value("jank_alerts", False)) else "disable"
                )

            performance_candidate = _resolve_metrics_value("performance_alert_mode", None)
            if performance_candidate is not None:
                candidate = str(performance_candidate).lower()
                if candidate in {"enable", "jsonl", "disable"}:
                    performance_mode = candidate
            elif metrics_config is not None:
                performance_mode = (
                    "enable"
                    if bool(_resolve_metrics_value("performance_alerts", False))
                    else "disable"
                )

            reduce_dispatch = reduce_mode == "enable"
            overlay_dispatch = overlay_mode == "enable"
            jank_dispatch = jank_mode == "enable"
            performance_dispatch = performance_mode == "enable"
            reduce_logging = reduce_mode in {"enable", "jsonl"}
            overlay_logging = overlay_mode in {"enable", "jsonl"}
            jank_logging = jank_mode in {"enable", "jsonl"}
            performance_logging = performance_mode in {"enable", "jsonl"}

            # Kategorie / severity / progi (z możliwością override przez resolver)
            reduce_category = _resolve_metrics_value("reduce_motion_category", "ui.performance")
            reduce_active = _resolve_metrics_value("reduce_motion_severity_active", "warning")
            reduce_recovered = _resolve_metrics_value("reduce_motion_severity_recovered", "info")

            overlay_category = _resolve_metrics_value("overlay_alert_category", "ui.performance")
            overlay_exceeded = _resolve_metrics_value("overlay_alert_severity_exceeded", "warning")
            overlay_recovered = _resolve_metrics_value("overlay_alert_severity_recovered", "info")
            overlay_critical = _resolve_metrics_value("overlay_alert_severity_critical", "critical")
            overlay_threshold_raw = _resolve_metrics_value("overlay_alert_critical_threshold", 2)

            jank_category = _resolve_metrics_value("jank_alert_category", "ui.performance")
            jank_spike = _resolve_metrics_value("jank_alert_severity_spike", "warning")
            jank_critical = _resolve_metrics_value("jank_alert_severity_critical", None)
            jank_threshold_raw = _resolve_metrics_value("jank_alert_critical_over_ms", None)

            performance_category = _resolve_metrics_value("performance_category", "ui.performance")
            performance_warning = _resolve_metrics_value("performance_severity_warning", "warning")
            performance_critical = _resolve_metrics_value(
                "performance_severity_critical", "critical"
            )
            performance_recovered = _resolve_metrics_value("performance_severity_recovered", "info")
            performance_event_warning_raw = _resolve_metrics_value(
                "performance_event_to_frame_warning_ms", 45.0
            )
            performance_event_critical_raw = _resolve_metrics_value(
                "performance_event_to_frame_critical_ms", 60.0
            )
            cpu_warning_raw = _resolve_metrics_value("cpu_utilization_warning_percent", 85.0)
            cpu_critical_raw = _resolve_metrics_value("cpu_utilization_critical_percent", 95.0)
            gpu_warning_raw = _resolve_metrics_value("gpu_utilization_warning_percent", None)
            gpu_critical_raw = _resolve_metrics_value("gpu_utilization_critical_percent", None)
            ram_warning_raw = _resolve_metrics_value("ram_usage_warning_megabytes", None)
            ram_critical_raw = _resolve_metrics_value("ram_usage_critical_megabytes", None)

            sink_kwargs: UiTelemetryAlertOptions = {
                "jsonl_path": telemetry_log,
                "enable_reduce_motion_alerts": reduce_dispatch,
                "enable_overlay_alerts": overlay_dispatch,
                "log_reduce_motion_events": reduce_logging,
                "log_overlay_events": overlay_logging,
                "enable_jank_alerts": jank_dispatch,
                "log_jank_events": jank_logging,
                "enable_performance_alerts": performance_dispatch,
                "log_performance_events": performance_logging,
                "reduce_motion_category": reduce_category,
                "reduce_motion_severity_active": reduce_active,
                "reduce_motion_severity_recovered": reduce_recovered,
                "overlay_category": overlay_category,
                "overlay_severity_exceeded": overlay_exceeded,
                "overlay_severity_recovered": overlay_recovered,
                "jank_category": jank_category,
                "jank_severity_spike": jank_spike,
                "performance_category": performance_category,
                "performance_severity_warning": performance_warning,
                "performance_severity_critical": performance_critical,
                "performance_severity_recovered": performance_recovered,
            }

            # Walidacja/projekcja progów
            overlay_threshold_value: int | None = None
            if overlay_threshold_raw is not None:
                try:
                    overlay_threshold_value = int(overlay_threshold_raw)
                except (TypeError, ValueError):
                    _LOGGER.debug(
                        "Nieprawidłowy próg overlay_alert_critical_threshold=%s",
                        overlay_threshold_raw,
                    )
                else:
                    sink_kwargs["overlay_critical_threshold"] = overlay_threshold_value

            jank_threshold_value: float | None = None
            if jank_threshold_raw is not None:
                try:
                    jank_threshold_value = float(jank_threshold_raw)
                except (TypeError, ValueError):
                    _LOGGER.debug(
                        "Nieprawidłowy próg jank_alert_critical_over_ms=%s", jank_threshold_raw
                    )
                else:
                    sink_kwargs["jank_critical_over_ms"] = jank_threshold_value

            def _normalize_optional_float(value: object, *, field_name: str) -> float | None:
                if value in (None, ""):
                    return None
                if not isinstance(
                    value, (str, bytes, bytearray, memoryview, SupportsFloat, SupportsIndex)
                ):
                    _LOGGER.debug("Nieprawidłowy próg %s=%s", field_name, value)
                    return None
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    _LOGGER.debug("Nieprawidłowy próg %s=%s", field_name, value)
                    return None
                return numeric

            performance_event_warning = _normalize_optional_float(
                performance_event_warning_raw,
                field_name="performance_event_to_frame_warning_ms",
            )
            performance_event_critical = _normalize_optional_float(
                performance_event_critical_raw,
                field_name="performance_event_to_frame_critical_ms",
            )
            cpu_warning_percent = _normalize_optional_float(
                cpu_warning_raw, field_name="cpu_utilization_warning_percent"
            )
            cpu_critical_percent = _normalize_optional_float(
                cpu_critical_raw, field_name="cpu_utilization_critical_percent"
            )
            gpu_warning_percent = _normalize_optional_float(
                gpu_warning_raw, field_name="gpu_utilization_warning_percent"
            )
            gpu_critical_percent = _normalize_optional_float(
                gpu_critical_raw, field_name="gpu_utilization_critical_percent"
            )
            ram_warning_megabytes = _normalize_optional_float(
                ram_warning_raw, field_name="ram_usage_warning_megabytes"
            )
            ram_critical_megabytes = _normalize_optional_float(
                ram_critical_raw, field_name="ram_usage_critical_megabytes"
            )

            sink_kwargs["performance_event_to_frame_warning_ms"] = performance_event_warning
            sink_kwargs["performance_event_to_frame_critical_ms"] = performance_event_critical
            sink_kwargs["cpu_utilization_warning_percent"] = cpu_warning_percent
            sink_kwargs["cpu_utilization_critical_percent"] = cpu_critical_percent
            sink_kwargs["gpu_utilization_warning_percent"] = gpu_warning_percent
            sink_kwargs["gpu_utilization_critical_percent"] = gpu_critical_percent
            sink_kwargs["ram_usage_warning_megabytes"] = ram_warning_megabytes
            sink_kwargs["ram_usage_critical_megabytes"] = ram_critical_megabytes

            if overlay_critical is not None:
                sink_kwargs["overlay_severity_critical"] = overlay_critical
            if jank_critical is not None:
                sink_kwargs["jank_severity_critical"] = jank_critical

            settings_payload: dict[str, object] = {
                "jsonl_path": str(telemetry_log),
                "reduce_mode": reduce_mode,
                "overlay_mode": overlay_mode,
                "jank_mode": jank_mode,
                "performance_mode": performance_mode,
                "reduce_motion_alerts": reduce_dispatch,
                "overlay_alerts": overlay_dispatch,
                "jank_alerts": jank_dispatch,
                "performance_alerts": performance_dispatch,
                "reduce_motion_logging": reduce_logging,
                "overlay_logging": overlay_logging,
                "jank_logging": jank_logging,
                "performance_logging": performance_logging,
                "reduce_motion_category": reduce_category,
                "reduce_motion_severity_active": reduce_active,
                "reduce_motion_severity_recovered": reduce_recovered,
                "overlay_category": overlay_category,
                "overlay_severity_exceeded": overlay_exceeded,
                "overlay_severity_recovered": overlay_recovered,
                "overlay_severity_critical": overlay_critical,
                "overlay_critical_threshold": overlay_threshold_value,
                "jank_category": jank_category,
                "jank_severity_spike": jank_spike,
                "jank_severity_critical": jank_critical,
                "jank_critical_over_ms": jank_threshold_value,
                "performance_category": performance_category,
                "performance_severity_warning": performance_warning,
                "performance_severity_critical": performance_critical,
                "performance_severity_recovered": performance_recovered,
                "performance_event_to_frame_warning_ms": performance_event_warning,
                "performance_event_to_frame_critical_ms": performance_event_critical,
                "cpu_utilization_warning_percent": cpu_warning_percent,
                "cpu_utilization_critical_percent": cpu_critical_percent,
                "gpu_utilization_warning_percent": gpu_warning_percent,
                "gpu_utilization_critical_percent": gpu_critical_percent,
                "ram_usage_warning_megabytes": ram_warning_megabytes,
                "ram_usage_critical_megabytes": ram_critical_megabytes,
            }
            if resolver is not None:
                risk_profile_meta = resolver.metadata()

            summary_payload: Mapping[str, Any] | None = None
            if risk_profile_meta is not None:
                sink_kwargs["risk_profile"] = dict(risk_profile_meta)
                settings_payload["risk_profile"] = dict(risk_profile_meta)
                summary_payload = risk_profile_meta.get("summary")
                if summary_payload is None and summarize_risk_profile is not None:
                    try:
                        summary_payload = summarize_risk_profile(risk_profile_meta)
                    except Exception:  # pragma: no cover - defensywne
                        summary_payload = None
            if summary_payload:
                settings_payload["risk_profile_summary"] = dict(summary_payload)
            if metrics_risk_profiles_file is not None:
                settings_payload["risk_profiles_file"] = dict(metrics_risk_profiles_file)

            audit_backend = _build_ui_alert_audit_metadata(
                alert_router,
                requested_backend=getattr(metrics_config, "ui_alerts_audit_backend", None),
            )
            if metrics_config is None and audit_backend.get("backend") == "file":
                audit_backend = dict(audit_backend)
                audit_backend["backend"] = "memory"
            settings_payload["audit"] = audit_backend

            metrics_sinks.append(
                UiTelemetryAlertSink(alert_router, capability_guard=capability_guard, **sink_kwargs)
            )
            metrics_ui_alert_path = telemetry_log
            metrics_ui_alert_sink_active = True
            metrics_ui_alerts_settings = settings_payload
            try:
                metrics_ui_alerts_metadata = file_reference_metadata(
                    telemetry_log, role="ui_alerts_jsonl"
                )
            except Exception:  # pragma: no cover - diagnostyka pomocnicza
                _LOGGER.debug("Nie udało się zebrać metadanych logu alertów UI", exc_info=True)
            else:
                metrics_security_payload["metrics_ui_alerts"] = metrics_ui_alerts_metadata
        except Exception:  # pragma: no cover - nie blokujemy startu runtime
            _LOGGER.exception("Nie udało się zainicjalizować UiTelemetryAlertSink")

        # Jeśli tylko profil/plik profili – również pokaż w settings
        if metrics_ui_alerts_settings is None and risk_profile_meta is not None:
            metrics_ui_alerts_settings = {"risk_profile": dict(risk_profile_meta)}
            if risk_profile_meta.get("summary"):
                metrics_ui_alerts_settings["risk_profile_summary"] = dict(
                    risk_profile_meta["summary"]
                )  # type: ignore[index]

        if metrics_risk_profiles_file is not None:
            if metrics_ui_alerts_settings is None:
                metrics_ui_alerts_settings = {
                    "risk_profiles_file": dict(metrics_risk_profiles_file)
                }
            else:
                metrics_ui_alerts_settings = dict(metrics_ui_alerts_settings)
                metrics_ui_alerts_settings["risk_profiles_file"] = dict(metrics_risk_profiles_file)

    if metrics_security_payload:
        warnings_detected = log_security_warnings(
            metrics_security_payload,
            fail_on_warnings=False,
            logger=_LOGGER,
            context="runtime.bootstrap",
        )
        if warnings_detected:
            for entry in collect_security_warnings(metrics_security_payload):
                metrics_security_warnings.extend(str(item) for item in entry.get("warnings", []))

    if metrics_service_enabled:
        if metrics_auth_metadata and not metrics_auth_metadata.get("token_configured"):
            metrics_security_warnings.append(
                (
                    "MetricsService ma włączone API bez tokenu autoryzacyjnego – "
                    "ustaw runtime.metrics_service.auth_token_env lub skonfiguruj RBAC."
                )
            )
        if metrics_tls_enabled is False:
            metrics_security_warnings.append(
                "MetricsService działa bez TLS – włącz runtime.metrics_service.tls.enabled lub dostarcz certyfikaty."
            )

    if metrics_security_warnings:
        metrics_security_warnings = list(dict.fromkeys(metrics_security_warnings))

    if (
        build_metrics_server_from_config is not None
        and metrics_service_enabled
        and not offline_mode
    ):
        try:
            # Najpierw spróbuj najnowszej sygnatury (cfg, sinks, alerts_router, token_validator)
            try:
                metrics_server = build_metrics_server_from_config(  # type: ignore[call-arg]
                    core_config.metrics_service,
                    sinks=metrics_sinks or None,
                    alerts_router=alert_router,
                    token_validator=metrics_token_validator,
                    capability_guard=capability_guard,
                )
            except TypeError:
                if metrics_token_validator is not None or capability_guard is not None:
                    raise
                # Następnie (cfg, alerts_router, token_validator)
                try:
                    metrics_server = build_metrics_server_from_config(  # type: ignore[call-arg]
                        core_config.metrics_service,
                        alerts_router=alert_router,
                        token_validator=metrics_token_validator,
                    )
                except TypeError:
                    # Potem (cfg, sinks, token_validator)
                    try:
                        metrics_server = build_metrics_server_from_config(  # type: ignore[call-arg]
                            core_config.metrics_service,
                            sinks=metrics_sinks or None,
                            token_validator=metrics_token_validator,
                        )
                    except TypeError:
                        # Kolejny fallback (cfg, token_validator)
                        try:
                            metrics_server = build_metrics_server_from_config(
                                core_config.metrics_service,
                                token_validator=metrics_token_validator,
                            )
                        except TypeError:
                            # Najstarsza postać: tylko (cfg)
                            metrics_server = build_metrics_server_from_config(
                                core_config.metrics_service  # type: ignore[arg-type]
                            )

            if metrics_server is not None:
                _start_bootstrap_component(metrics_server, cleanup)
                _LOGGER.info(
                    "Serwer MetricsService uruchomiony na %s",
                    getattr(metrics_server, "address", "unknown"),
                )
        except Exception:  # pragma: no cover - telemetria jest opcjonalna
            _LOGGER.exception("Nie udało się uruchomić MetricsService – kontynuuję bez telemetrii")
            metrics_server = None

    risk_config = getattr(core_config, "risk_service", None)
    if risk_config is not None:
        risk_service_enabled = bool(getattr(risk_config, "enabled", True))
        if offline_mode and risk_service_enabled:
            _LOGGER.info(
                "Tryb offline: pomijam uruchomienie RiskService w środowisku %s.",
                environment.name,
            )
            risk_service_enabled = False
        tls_config = getattr(risk_config, "tls", None)
        if tls_config is not None:
            from bot_core.security import tls_audit as _tls_audit

            risk_tls_configured = True
            tls_report = _tls_audit.audit_tls_entry(
                tls_config,
                role_prefix="risk_tls",
                env=os.environ,
            )
            risk_tls_enabled = bool(tls_report.get("enabled"))
            risk_security_payload["tls"] = tls_report
            if tls_report.get("warnings"):
                risk_security_warnings.extend(str(item) for item in tls_report.get("warnings", ()))
            if tls_report.get("errors"):
                risk_security_warnings.extend(str(item) for item in tls_report.get("errors", ()))
        else:
            risk_tls_enabled = False
        token_value = _config_value(risk_config, "auth_token", "token")
        token_str = str(token_value).strip() if token_value else ""
        rbac_entries = tuple(getattr(risk_config, "rbac_tokens", ()) or ())
        if rbac_entries:
            try:
                risk_token_validator = build_service_token_validator(
                    rbac_entries,
                    default_scope="risk.read",
                )
            except Exception:  # pragma: no cover - diagnostyka konfiguracji
                _LOGGER.exception("Nie udało się zbudować walidatora RBAC dla RiskService")
                risk_token_validator = None
                risk_service_enabled = False
                risk_security_warnings.append(
                    "Nie udało się zainicjalizować walidatora RBAC RiskService"
                )
            else:
                risk_security_payload["rbac_tokens"] = risk_token_validator.metadata()
        risk_auth_metadata = {
            "token_configured": bool(token_str) or bool(risk_token_validator),
        }
        if token_str:
            risk_auth_metadata["token_length"] = len(token_str)
        if risk_token_validator is not None:
            validator_meta = risk_token_validator.metadata()
            risk_auth_metadata["rbac_tokens"] = validator_meta.get("tokens", [])
            risk_auth_metadata["default_scope"] = validator_meta.get("default_scope")
        risk_security_payload["auth"] = risk_auth_metadata

    if (
        build_risk_server_from_config is not None
        and risk_config is not None
        and risk_service_enabled
        and not offline_mode
    ):
        try:
            try:
                risk_candidate = build_risk_server_from_config(
                    risk_config,
                    token_validator=risk_token_validator,
                )
            except TypeError:
                if risk_token_validator is not None:
                    raise
                risk_candidate = build_risk_server_from_config(risk_config)
        except Exception:  # pragma: no cover - risk service jest opcjonalny
            _LOGGER.exception("Nie udało się zbudować konfiguracji RiskService")
        else:
            if risk_candidate is not None:
                try:
                    _start_bootstrap_component(risk_candidate, cleanup)
                except Exception:  # pragma: no cover - brak krytyczny, kontynuujemy bez serwera
                    _LOGGER.exception(
                        "Nie udało się uruchomić RiskService – kontynuuję bez serwera ryzyka"
                    )
                else:
                    risk_server = risk_candidate
                    risk_snapshot_store = getattr(risk_candidate, "store", None)
                    _LOGGER.info(
                        "Serwer RiskService uruchomiony na %s",
                        getattr(risk_candidate, "address", "unknown"),
                    )
                    if risk_snapshot_builder is not None:
                        try:
                            initial_snapshot = risk_snapshot_builder.build(profile.name)
                            if initial_snapshot is not None:
                                risk_candidate.publish(initial_snapshot)
                                if risk_metrics_exporter is not None:
                                    try:
                                        risk_metrics_exporter(initial_snapshot)
                                    except Exception:  # pragma: no cover - diagnostyka eksportera
                                        _LOGGER.debug(
                                            "Nie udało się zaktualizować metryk ryzyka początkowym snapshotem",
                                            exc_info=True,
                                        )
                        except Exception:  # pragma: no cover - diagnostyka
                            _LOGGER.debug(
                                "Nie udało się opublikować początkowego stanu ryzyka",
                                exc_info=True,
                            )
                        if RiskSnapshotPublisher is not None:
                            publish_interval = 5.0
                            normalized_profiles: tuple[str, ...] = ()
                            try:
                                interval_raw = getattr(risk_config, "publish_interval_seconds", 5.0)
                                publish_interval = float(interval_raw)
                            except (TypeError, ValueError):
                                _LOGGER.debug(
                                    "Nieprawidłowy interwał publish_interval_seconds – używam domyślnego 5s",
                                    exc_info=True,
                                )
                                publish_interval = 5.0
                            raw_profiles = getattr(risk_config, "profiles", ()) or ()
                            normalized_profiles = tuple(
                                dict.fromkeys(
                                    str(name).strip() for name in raw_profiles if str(name).strip()
                                )
                            )
                            try:
                                sinks = [risk_candidate.publish]
                                if risk_metrics_exporter is not None:
                                    sinks.append(risk_metrics_exporter)
                                publisher = RiskSnapshotPublisher(
                                    risk_snapshot_builder,
                                    profiles=normalized_profiles or None,
                                    interval_seconds=publish_interval,
                                    sinks=sinks,
                                )
                                _start_bootstrap_component(publisher, cleanup)
                            except Exception:  # pragma: no cover - diagnostyka publikatora
                                _LOGGER.exception("Nie udało się uruchomić RiskSnapshotPublisher")
                            else:
                                risk_snapshot_publisher = publisher
                    _LOGGER.info(
                        "RiskSnapshotPublisher aktywny (profili=%s, interwał=%.2fs)",
                        ",".join(normalized_profiles) if normalized_profiles else "auto",
                        publish_interval,
                    )

    if reset_risk_profile_store is not None:
        try:
            reset_risk_profile_store()
        except Exception:  # pragma: no cover - defensywne czyszczenie
            _LOGGER.debug("Nie udało się zresetować presetów profili ryzyka", exc_info=True)

    if risk_security_payload:
        warnings_detected = log_security_warnings(
            risk_security_payload,
            fail_on_warnings=False,
            logger=_LOGGER,
            context="risk_service",
        )
        if warnings_detected:
            for entry in collect_security_warnings(risk_security_payload):
                risk_security_warnings.extend(str(item) for item in entry.get("warnings", []))

    if risk_service_enabled:
        if risk_auth_metadata and not risk_auth_metadata.get("token_configured"):
            risk_security_warnings.append(
                "RiskService ma włączone API bez tokenu autoryzacyjnego – ustaw runtime.risk_service.auth_token."
            )
        if risk_tls_enabled is False:
            risk_security_warnings.append(
                "RiskService działa bez TLS – włącz runtime.risk_service.tls.enabled lub dostarcz certyfikaty."
            )

    reported_risk_warnings: list[str] | None
    if risk_security_warnings:
        reported_risk_warnings = list(dict.fromkeys(risk_security_warnings))
    elif risk_security_payload or risk_tls_configured:
        reported_risk_warnings = []
    else:
        reported_risk_warnings = None

    execution_service: CoreExecutionService | None = None
    if env_enum in {Environment.PAPER, Environment.TESTNET}:
        execution_service = _initialize_paper_execution_service(
            core_config=core_config,
            environment=environment,
            risk_profile=selected_profile,
            runtime_paths=runtime_paths,
        )
    live_readiness_checklist: Sequence[Mapping[str, Any]] | None = None
    live_signature_verification: Mapping[str, Any] | None = None
    if env_enum is Environment.LIVE:
        document_root = config_path_obj.parent
        try:
            live_readiness_checklist = build_live_readiness_checklist(
                core_config=core_config,
                environment=environment,
                risk_profile_name=selected_profile,
                risk_profile_config=risk_profile_config,
                alert_router=alert_router,
                alert_channels=alert_channels,
                audit_log=audit_log,
                document_root=document_root,
            )
        except Exception:  # pragma: no cover - diagnostyka checklisty
            live_readiness_checklist = None
            _LOGGER.exception("Nie udało się zbudować checklisty live readiness")
        try:
            live_signature_verification = _validate_live_signatures(
                environment,
                document_root=document_root,
            )
        except LiveSignatureVerificationError as exc:
            if getattr(environment, "live_readiness", None) is None:
                _LOGGER.warning(
                    "Pominięto weryfikację podpisów live dla %s: brak sekcji live_readiness.",
                    environment.name,
                )
                live_signature_verification = None
            elif _live_signature_error_is_configuration_error(exc):
                raise RuntimeError(
                    f"Nie można aktywować środowiska live '{environment.name}': {exc}"
                ) from exc
            elif _live_signature_error_is_missing_document(exc):
                raise RuntimeError(
                    f"Nie można aktywować środowiska live '{environment.name}': {exc}"
                ) from exc
            elif _allow_invalid_live_signatures() or _is_test_mode():
                _LOGGER.warning(
                    "Nieudana weryfikacja podpisów live dla %s: %s. "
                    "Kontynuacja w trybie testowym/override.",
                    environment.name,
                    exc,
                )
                verification_documents: list[dict[str, Any]] = []
                verification_documents_by_name: dict[str, dict[str, Any]] = {}
                readiness_metadata = (
                    extract_live_readiness_metadata(live_readiness_checklist)
                    if live_readiness_checklist is not None
                    else {}
                )
                readiness_config = getattr(environment, "live_readiness", None)
                readiness_documents = None
                if isinstance(readiness_metadata, Mapping):
                    readiness_documents = readiness_metadata.get("documents")
                if not isinstance(readiness_documents, Sequence) or isinstance(
                    readiness_documents, (str, bytes)
                ):
                    if readiness_config is not None:
                        readiness_documents = getattr(readiness_config, "documents", None)
                if isinstance(readiness_documents, Sequence) and not isinstance(
                    readiness_documents, (str, bytes)
                ):
                    filtered_documents = _filter_live_verification_documents(
                        readiness_config=readiness_config,
                        readiness_documents=tuple(
                            entry for entry in readiness_documents if isinstance(entry, Mapping)
                        ),
                    )
                    for entry in filtered_documents:
                        name = str(entry.get("name", "")).strip()
                        if not name:
                            continue
                        doc_payload: dict[str, Any] = {"name": name}
                        for key in (
                            "required",
                            "status",
                            "path",
                            "resolved_path",
                            "signature_path",
                            "sha256",
                            "computed_sha256",
                            "signed",
                            "signed_at",
                        ):
                            if key in entry:
                                doc_payload[key] = entry[key]
                        if entry.get("reasons"):
                            doc_payload["reasons"] = tuple(entry.get("reasons", ()))
                        if entry.get("signed_by"):
                            doc_payload["signed_by"] = tuple(entry.get("signed_by", ()))
                        verification_documents.append(doc_payload)
                        verification_documents_by_name[name] = doc_payload
                normalized_documents_by_name = _normalize_documents_map(
                    verification_documents_by_name
                )
                partial_verification = getattr(exc, "partial_verification", None)
                partial_documents_by_name: Mapping[str, Any] | None = None
                partial_documents: Mapping[str, Any] | None = None
                partial_categories: Mapping[str, Any] | None = None
                partial_detected_categories: Mapping[str, Any] | None = None
                if isinstance(partial_verification, Mapping):
                    candidate_docs_by_name = partial_verification.get("documents_by_name")
                    if isinstance(candidate_docs_by_name, Mapping):
                        partial_documents_by_name = _normalize_documents_map(candidate_docs_by_name)
                    candidate_docs = partial_verification.get("documents")
                    if isinstance(candidate_docs, Mapping):
                        partial_documents = _normalize_documents_map(candidate_docs)
                    candidate_categories = partial_verification.get("categories")
                    if isinstance(candidate_categories, Mapping):
                        partial_categories = {
                            "compliance": bool(candidate_categories.get("compliance")),
                            "risk": bool(candidate_categories.get("risk")),
                            "penetration": bool(candidate_categories.get("penetration")),
                        }
                    candidate_detected = partial_verification.get("detected_categories")
                    if isinstance(candidate_detected, Mapping):
                        partial_detected_categories = {
                            "compliance": bool(candidate_detected.get("compliance")),
                            "risk": bool(candidate_detected.get("risk")),
                            "penetration": bool(candidate_detected.get("penetration")),
                        }

                documents_by_name_payload = (
                    partial_documents_by_name or normalized_documents_by_name
                )
                documents_payload = partial_documents or documents_by_name_payload

                # W testach/CI nie przerywamy bootstrapa na invalid signatures,
                # aby checklistę live dało się zweryfikować w testach.
                invalid_categories, invalid_detected_categories = (
                    summarize_live_categories_from_documents(documents_by_name_payload)
                )

                live_signature_verification = {
                    "status": "invalid",
                    "error": str(exc),
                    "environment": environment.name,
                    "documents": documents_payload,
                    "documents_by_name": documents_by_name_payload,
                    "categories": partial_categories or invalid_categories,
                    "detected_categories": partial_detected_categories
                    or invalid_detected_categories,
                }
            else:
                raise RuntimeError(
                    f"Nie można aktywować środowiska live '{environment.name}': {exc}"
                ) from exc

    return BootstrapContext(
        core_config=core_config,
        environment=environment,
        runtime_paths=runtime_paths,
        credentials=credentials,
        adapter=adapter,
        risk_engine=risk_engine,
        risk_repository=risk_repository,
        alert_router=alert_router,
        alert_channels=alert_channels,
        audit_log=audit_log,
        adapter_settings=environment.adapter_settings,
        decision_journal=decision_journal,
        risk_decision_log=risk_decision_log,
        risk_profile_name=selected_profile,
        risk_profile_config=risk_profile_config,
        risk_manager_settings=risk_manager_settings,
        license_validation=license_result,
        license_capabilities=getattr(license_result, "capabilities", None),
        capability_guard=capability_guard,
        decision_engine_config=decision_engine_config,
        decision_orchestrator=decision_orchestrator,
        decision_tco_report_path=decision_tco_report_path,
        decision_tco_warnings=tuple(decision_tco_warnings) if decision_tco_warnings else None,
        tco_reporter=tco_reporter,
        portfolio_governor_config=portfolio_governor_config,
        portfolio_governor=portfolio_governor,
        metrics_server=metrics_server,
        metrics_ui_alerts_path=metrics_ui_alert_path,
        metrics_jsonl_path=metrics_jsonl_path,
        metrics_ui_alert_sink_active=metrics_ui_alert_sink_active,
        metrics_service_enabled=metrics_service_enabled,
        metrics_ui_alerts_metadata=metrics_ui_alerts_metadata,
        metrics_jsonl_metadata=metrics_jsonl_metadata,
        metrics_security_warnings=tuple(metrics_security_warnings)
        if metrics_security_warnings
        else None,
        metrics_security_metadata=metrics_security_payload if metrics_security_payload else None,
        metrics_ui_alerts_settings=metrics_ui_alerts_settings,
        metrics_token_validator=metrics_token_validator,
        risk_server=risk_server,
        risk_snapshot_store=risk_snapshot_store,
        risk_snapshot_builder=risk_snapshot_builder,
        risk_snapshot_publisher=risk_snapshot_publisher,
        risk_service_enabled=risk_service_enabled,
        risk_security_metadata=risk_security_payload if risk_security_payload else None,
        risk_security_warnings=reported_risk_warnings,
        risk_token_validator=risk_token_validator,
        portfolio_decision_log=portfolio_decision_log,
        ai_manager=ai_manager_instance,
        ai_models_loaded=tuple(ai_models_loaded) if ai_models_loaded else None,
        ai_threshold_bps=ai_threshold_bps,
        ai_model_bindings=ai_model_bindings,
        ai_ensembles_registered=tuple(ai_ensembles_registered) if ai_ensembles_registered else None,
        ai_pipeline_schedules=tuple(ai_pipeline_schedules) if ai_pipeline_schedules else None,
        ai_pipeline_pending=tuple(ai_pipeline_pending) if ai_pipeline_pending else None,
        execution_service=execution_service,
        live_readiness_checklist=live_readiness_checklist,
        live_signature_verification=live_signature_verification,
        exchange_health_results=health_results,
    )


_EXCHANGE_REQUIRED_MODULES: Mapping[str, tuple[str, ...]] = {
    "binance_futures": ("futures",),
    "kraken_futures": ("futures",),
    "zonda_futures": ("futures", "rare_exchanges"),
    "zonda_spot": ("rare_exchanges",),
}

_ADVANCED_ALERT_TYPES = frozenset({"sms", "signal", "whatsapp", "messenger"})

_SMS_PROVIDERS_MODULE = "bot_core.alerts.channels.providers"
_SMS_PROVIDERS_STUB_FLAG = "__bootstrap_sms_provider_stub__"
_ISO_COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")
_E164_PATTERN = re.compile(r"^\+[1-9]\d{1,14}$")
_ALPHANUMERIC_SENDER_PATTERN = re.compile(r"^[A-Z0-9 _-]+$", re.IGNORECASE)


def _ensure_environment_allowed(guard: "CapabilityGuard", environment: Environment) -> None:
    aliases: tuple[str, ...]
    if environment is Environment.TESTNET:
        aliases = ("testnet", "demo", "paper")
        message = "Licencja nie obejmuje środowiska demo/testnet."
    elif environment is Environment.PAPER:
        aliases = ("paper", "demo")
        message = "Licencja nie obejmuje środowiska paper."
    else:
        aliases = ("live",)
        message = "Licencja nie obejmuje trybu live. Skontaktuj się z opiekunem licencji."

    for alias in aliases:
        if guard.capabilities.is_environment_allowed(alias):
            return
    raise LicenseCapabilityError(message, capability="environment")


def _enforce_exchange_capabilities(
    exchange_name: str, environment: Environment, guard: CapabilityGuard | None
) -> None:
    if guard is None:
        return

    guard.require_exchange(
        exchange_name,
        message=(
            f"Licencja nie obejmuje giełdy '{exchange_name}'. Skontaktuj się z opiekunem licencji."
        ),
    )

    required_modules = _EXCHANGE_REQUIRED_MODULES.get(exchange_name, ())
    for module in required_modules:
        if module == "futures":
            message = "Dodaj moduł Futures, aby aktywować handel kontraktami."
        elif module == "rare_exchanges":
            message = "Licencja nie obejmuje modułu Rare Exchanges wymaganego dla tej giełdy."
        else:
            message = None
        guard.require_module(module, message=message)

    _ensure_environment_allowed(guard, environment)

    if environment is Environment.LIVE:
        guard.require_edition("pro", message="Tryb live wymaga co najmniej edycji Pro.")


def _instantiate_adapter(
    exchange_name: str,
    credentials: ExchangeCredentials,
    factories: Mapping[str, ExchangeAdapterFactory],
    environment: Environment,
    *,
    settings: Mapping[str, Any] | None = None,
    offline_mode: bool = False,
    capability_guard: CapabilityGuard | None | EllipsisType = ...,
) -> ExchangeAdapter:
    guard = (
        get_capability_guard() if isinstance(capability_guard, EllipsisType) else capability_guard
    )
    _enforce_exchange_capabilities(exchange_name, environment, guard)

    try:
        factory = factories[exchange_name]
    except KeyError as exc:
        raise KeyError(f"Brak fabryki adaptera dla giełdy '{exchange_name}'") from exc
    try:
        config = ExchangeAdapterConfig(
            name=exchange_name,
            credentials=credentials,
            factory=factory,
            environment=environment,
            settings=settings or {},
        )
        return build_exchange_adapter(config)
    except RuntimeError as exc:
        if offline_mode and "ccxt" in str(exc).lower():
            from bot_core.exchanges.ccxt_adapter import (
                CCXTExchange,
            )

            dummy_client = CCXTExchange()  # type: ignore[call-arg]
            if not hasattr(dummy_client, "symbols"):
                dummy_client.symbols = []  # type: ignore[attr-defined]
            try:
                fallback_settings = dict(settings or {})
                fallback_settings.setdefault("client", dummy_client)
                config = ExchangeAdapterConfig(
                    name=exchange_name,
                    credentials=credentials,
                    factory=factory,
                    environment=environment,
                    settings=fallback_settings,
                )
                return build_exchange_adapter(config)
            except TypeError:
                pass
        raise


def _build_risk_decision_log(
    core_config: CoreConfig,
    environment: EnvironmentConfig,
    runtime_paths: RuntimePaths,
) -> RiskDecisionLog | None:
    config = getattr(core_config, "risk_decision_log", None)
    if config is None or not getattr(config, "enabled", True):
        return None

    configured_path = getattr(config, "path", None)
    log_path = runtime_paths.resolve_data_path(configured_path, default="risk_decisions.jsonl")

    max_entries = int(getattr(config, "max_entries", 1_000) or 1_000)
    signing_key = _load_risk_decision_log_key(config)
    signing_key_id = getattr(config, "signing_key_id", None)
    jsonl_fsync = bool(getattr(config, "jsonl_fsync", False))

    try:
        return RiskDecisionLog(
            max_entries=max_entries,
            jsonl_path=log_path,
            signing_key=signing_key,
            signing_key_id=str(signing_key_id) if signing_key_id else None,
            jsonl_fsync=jsonl_fsync,
        )
    except Exception:  # pragma: no cover - log jest opcjonalny
        _LOGGER.exception("Nie udało się zainicjalizować RiskDecisionLog")
        return None


def _load_risk_decision_log_key(config: object) -> bytes | None:
    env_name = getattr(config, "signing_key_env", None)
    if env_name:
        env_value = os.environ.get(str(env_name))
        if env_value:
            return env_value.encode("utf-8")
        _LOGGER.warning("RiskDecisionLog: zmienna środowiskowa %s nie jest ustawiona", env_name)

    key_path = getattr(config, "signing_key_path", None)
    if key_path:
        try:
            content = Path(str(key_path)).expanduser().read_bytes()
            stripped = content.strip()
            if stripped:
                return stripped
            _LOGGER.warning("RiskDecisionLog: plik %s nie zawiera klucza", key_path)
        except Exception as exc:  # pragma: no cover - diagnostyka konfiguracji
            _LOGGER.warning("RiskDecisionLog: błąd odczytu klucza z %s: %s", key_path, exc)

    key_value = getattr(config, "signing_key_value", None)
    if key_value not in (None, ""):
        return str(key_value).encode("utf-8")

    return None


def _resolve_risk_profile(
    profiles: Mapping[str, RiskProfileConfig],
    profile_name: str,
) -> RiskProfileConfig:
    try:
        return profiles[profile_name]
    except KeyError as exc:
        raise KeyError(f"Profil ryzyka '{profile_name}' nie istnieje w konfiguracji") from exc


def build_alert_channels(
    *,
    core_config: CoreConfig,
    environment: EnvironmentConfig,
    secret_manager: SecretManager,
    runtime_paths: RuntimePaths | None = None,
    capability_guard: CapabilityGuard | None | EllipsisType = ...,
) -> tuple[Mapping[str, AlertChannel], DefaultAlertRouter, AlertAuditLog]:
    from bot_core.runtime import observability as _observability

    channels, router, audit_log = _observability.build_alert_channels(
        core_config=core_config,
        environment=environment,
        secret_manager=secret_manager,
        runtime_paths=runtime_paths,
        capability_guard=capability_guard,
    )
    return channels, router, audit_log


def _build_decision_journal(
    environment: EnvironmentConfig, runtime_paths: RuntimePaths
) -> TradingDecisionJournal | None:
    config: DecisionJournalConfig | None = getattr(environment, "decision_journal", None)
    if config is None:
        return None

    backend = getattr(config, "backend", "memory").lower()
    if backend == "memory":
        return InMemoryTradingDecisionJournal()
    if backend == "file":
        directory = runtime_paths.resolve_data_path(
            getattr(config, "directory", None), default="decisions"
        )
        return JsonlTradingDecisionJournal(
            directory=directory,
            filename_pattern=config.filename_pattern,
            retention_days=config.retention_days,
            fsync=config.fsync,
        )
    return None


def _build_portfolio_decision_log(
    core_config: CoreConfig, environment: EnvironmentConfig, runtime_paths: RuntimePaths
) -> PortfolioDecisionLog | None:
    config = getattr(core_config, "portfolio_decision_log", None)
    if config is None or not getattr(config, "enabled", True):
        return None

    configured_path = getattr(config, "path", None)
    log_path = runtime_paths.resolve_data_path(configured_path, default="portfolio_decisions.jsonl")

    max_entries = int(getattr(config, "max_entries", 512) or 512)
    signing_key = _load_portfolio_decision_log_key(config)
    signing_key_id = getattr(config, "signing_key_id", None)
    jsonl_fsync = bool(getattr(config, "jsonl_fsync", False))

    try:
        return PortfolioDecisionLog(
            max_entries=max_entries,
            jsonl_path=log_path,
            signing_key=signing_key,
            signing_key_id=str(signing_key_id) if signing_key_id else None,
            jsonl_fsync=jsonl_fsync,
        )
    except Exception:  # pragma: no cover - log portfelowy jest opcjonalny
        _LOGGER.exception("Nie udało się zainicjalizować PortfolioDecisionLog")
        return None


def _load_portfolio_decision_log_key(config: object) -> bytes | None:
    env_name = getattr(config, "signing_key_env", None)
    if env_name:
        env_value = os.environ.get(str(env_name))
        if env_value:
            return env_value.encode("utf-8")
        _LOGGER.warning(
            "PortfolioDecisionLog: zmienna środowiskowa %s nie jest ustawiona", env_name
        )

    key_path = getattr(config, "signing_key_path", None)
    if key_path:
        try:
            content = Path(str(key_path)).expanduser().read_bytes()
            stripped = content.strip()
            if stripped:
                return stripped
            _LOGGER.warning("PortfolioDecisionLog: plik %s nie zawiera klucza", key_path)
        except Exception as exc:  # pragma: no cover - diagnostyka konfiguracji
            _LOGGER.warning("PortfolioDecisionLog: błąd odczytu klucza z %s: %s", key_path, exc)

    key_value = getattr(config, "signing_key_value", None)
    if key_value not in (None, ""):
        return str(key_value).encode("utf-8")

    return None


_build_telegram_channel = _observability._build_telegram_channel
_build_email_channel = _observability._build_email_channel
_build_sms_channel = _observability._build_sms_channel
_build_signal_channel = _observability._build_signal_channel
_build_whatsapp_channel = _observability._build_whatsapp_channel
_build_messenger_channel = _observability._build_messenger_channel
_resolve_sms_provider = _observability._resolve_sms_provider
_normalize_iso_country_code = _observability._normalize_iso_country_code
_validate_e164_number = _observability._validate_e164_number


def _install_sms_provider_stub() -> None:
    _observability._install_sms_provider_stub()


__all__ = [
    "BootstrapContext",
    "RuntimeEntrypoint",
    "bootstrap_environment",
    "catalog_runtime_entrypoints",
    "resolve_runtime_entrypoint",
    "get_registered_adapter_factories",
    "register_adapter_factory",
    "unregister_adapter_factory",
    "register_adapter_factory_from_path",
    "parse_adapter_factory_cli_specs",
    "temporary_adapter_factories",
    "build_alert_channels",
    "_install_sms_provider_stub",
]
