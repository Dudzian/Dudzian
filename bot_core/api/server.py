from __future__ import annotations

import sys

import base64
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Iterable as IterableABC
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
)

import grpc
import pandas as pd
from google.protobuf import empty_pb2, timestamp_pb2
from google.protobuf.json_format import MessageToDict

from bot_core.alerts import DefaultAlertRouter
from bot_core.ai import AdaptiveStrategyLearner, FilesystemModelRepository, ModelRepository
from bot_core.alerts.dispatcher import (
    AlertSeverity,
    ensure_offline_logging_sink,
    get_alert_dispatcher,
)
from bot_core.alerts.base import AlertMessage
from bot_core.auto_trader.contracts import normalize_decision_journal_entry
from bot_core.config.loader import load_core_config, load_runtime_app_config
from bot_core.config.models import CoreConfig, RuntimeAppConfig, RuntimeEntrypointConfig
from bot_core.data.base import OHLCVRequest
from bot_core.data.intervals import interval_to_milliseconds
from bot_core.marketplace import (
    MarketplaceTrustPolicy,
    PresetDocument,
    PresetRepository,
    decode_key_material,
)
from bot_core.execution.base import ExecutionContext, ExecutionService
from bot_core.execution.paper import MarketMetadata, PaperTradingExecutionService
from bot_core.generated import trading_pb2, trading_pb2_grpc
from bot_core.observability import get_global_metrics_registry
from bot_core.observability.exporters import LocalPrometheusExporter
from bot_core.runtime.startup import StartupCancelled, StartupGate
from bot_core.runtime._grpc_support import validate_plaintext_grpc_host
from bot_core.security.base import SecretManager, SecretStorage
from bot_core.exchanges.base import (
    Environment as ExchangeEnvironment,
    ExchangeCredentials,
    OrderRequest,
    AccountSnapshot,
)


def _build_trading_engine_stub() -> ModuleType:
    module = ModuleType("bot_core.trading.engine")

    @dataclass(slots=True)
    class TradingParameters:  # type: ignore[override]
        values: Mapping[str, float] | None = None
        metadata: Mapping[str, Any] | None = None

    module.__dict__.update(TradingParameters=TradingParameters, __all__=["TradingParameters"])
    return module


def _ensure_trading_engine_available() -> None:
    try:
        import bot_core.trading.engine  # noqa: F401
    except SyntaxError as exc:  # pragma: no cover - degradacja do stubu
        logging.getLogger(__name__).warning(
            "Import trading.engine zakończył się błędem składni: %s", exc
        )
        sys.modules["bot_core.trading.engine"] = _build_trading_engine_stub()
    except Exception as exc:  # pragma: no cover - inne błędy importu
        logging.getLogger(__name__).warning("Import trading.engine zgłosił wyjątek: %s", exc)


_ensure_trading_engine_available()


_LOGGER = logging.getLogger(__name__)

from bot_core.runtime.ai_retrain import LocalRetrainScheduler  # noqa: E402
from bot_core.runtime.journal import (  # noqa: E402
    AdaptiveDecisionJournal,
    aggregate_decision_statistics,
)
from bot_core.runtime.pipeline import (  # noqa: E402
    DailyTrendPipeline,
    build_daily_trend_pipeline,
    create_trading_controller,
)
from bot_core.runtime.realtime import DailyTrendRealtimeRunner  # noqa: E402
from bot_core.runtime.risk_service import (  # noqa: E402
    RiskSnapshot,
    RiskSnapshotBuilder,
    RiskSnapshotPublisher,
    RiskSnapshotStore,
)
from bot_core.strategies.catalog import DEFAULT_STRATEGY_CATALOG

_ISO_TO_INTERVAL: Mapping[str, str] = {
    "PT1M": "1m",
    "PT3M": "3m",
    "PT5M": "5m",
    "PT15M": "15m",
    "PT30M": "30m",
    "PT1H": "1h",
    "PT2H": "2h",
    "PT4H": "4h",
    "PT6H": "6h",
    "PT8H": "8h",
    "PT12H": "12h",
    "P1D": "1d",
    "P3D": "3d",
    "P1W": "1w",
    "P1M": "1M",
}
_INTERVAL_TO_ISO: Mapping[str, str] = {value: key for key, value in _ISO_TO_INTERVAL.items()}
_DEFAULT_COLUMNS: Sequence[str] = ("timestamp", "open", "high", "low", "close", "volume")


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp_from_ms(milliseconds: int) -> timestamp_pb2.Timestamp:
    seconds, remainder = divmod(int(milliseconds), 1000)
    timestamp = timestamp_pb2.Timestamp()
    timestamp.seconds = int(seconds)
    timestamp.nanos = int(remainder) * 1_000_000
    return timestamp


def _ms_from_timestamp(ts: Optional[timestamp_pb2.Timestamp]) -> Optional[int]:
    if ts is None:
        return None
    if ts.seconds == 0 and ts.nanos == 0:
        return None
    return int(ts.seconds) * 1000 + int(ts.nanos) // 1_000_000


def _iso_from_interval(interval: str) -> str:
    normalized = (interval or "").strip()
    if not normalized:
        return "PT1M"
    return _INTERVAL_TO_ISO.get(normalized, "PT1M")


def _interval_from_iso(granularity: Optional[trading_pb2.CandleGranularity], default: str) -> str:
    if granularity is None:
        return default
    iso = getattr(granularity, "iso8601_duration", "")
    normalized = (iso or "").strip() or None
    if normalized is None:
        return default
    return _ISO_TO_INTERVAL.get(normalized, default)


def _normalize_decision_record(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    normalized = normalize_decision_journal_entry(entry)
    if not isinstance(normalized, Mapping):
        raise TypeError("Normalized decision journal entry must be a mapping")
    return normalized


def _export_decision_records(journal: Any) -> list[Mapping[str, Any]]:
    if journal is None:
        return []
    try:
        exported = list(journal.export())
    except Exception:  # pragma: no cover - diagnostyka dziennika
        _LOGGER.debug("Nie udało się wyeksportować decision journal", exc_info=True)
        return []
    normalized: list[Mapping[str, Any]] = []
    for entry in exported:
        if isinstance(entry, Mapping):
            normalized.append(_normalize_decision_record(entry))
    return normalized


def _serialize_decision_mapping(entry: Mapping[str, Any]) -> dict[str, str]:
    serialized: dict[str, str] = {}
    for key, value in entry.items():
        if value is None:
            continue
        text: str
        if isinstance(value, bytes):
            try:
                text = value.decode("utf-8")
            except Exception:
                text = value.hex()
        elif isinstance(value, bool):
            text = "true" if value else "false"
        else:
            text = str(value)
        serialized[str(key)] = text
    return serialized


def _parse_iso_timestamp_safe(value: Any) -> datetime | None:
    """Konwertuje różne reprezentacje czasu na obiekt :class:`datetime`."""

    if value is None:
        return None

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)):
        if value <= 0:
            return None
        # Dopuszczamy zarówno sekundy jak i milisekundy od epoch.
        if value > 10_000_000_000:  # ~Sat, 20 Nov 2286 17:46:40 GMT w sekundach
            seconds = float(value) / 1000.0
        else:
            seconds = float(value)
        parsed = datetime.fromtimestamp(seconds, tz=timezone.utc)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _normalize_filter_values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, IterableABC) and not isinstance(value, (bytes, bytearray, Mapping)):
        candidates = [str(item) for item in value]
    else:
        candidates = [str(value)]
    normalized: set[str] = set()
    for candidate in candidates:
        text = str(candidate).strip()
        if text:
            normalized.add(text.lower())
    return normalized


def _filter_decision_records(
    records: Iterable[Mapping[str, Any]],
    filters: Mapping[str, Any] | None,
) -> list[Mapping[str, Any]]:
    if not records:
        return []
    filters = filters or {}
    event_filter = _normalize_filter_values(filters.get("event") or filters.get("events"))
    strategy_filter = _normalize_filter_values(filters.get("strategy") or filters.get("strategies"))
    symbol_filter = _normalize_filter_values(filters.get("symbol") or filters.get("symbols"))
    status_filter = _normalize_filter_values(filters.get("status") or filters.get("statuses"))
    side_filter = _normalize_filter_values(filters.get("side") or filters.get("sides"))
    environment_filter = _normalize_filter_values(filters.get("environment"))
    portfolio_filter = _normalize_filter_values(filters.get("portfolio"))
    risk_filter = _normalize_filter_values(
        filters.get("risk_profile") or filters.get("riskProfile")
    )
    since_filter = _parse_iso_timestamp_safe(filters.get("since"))
    until_filter = _parse_iso_timestamp_safe(filters.get("until"))

    filtered: list[Mapping[str, Any]] = []
    for entry in records:
        if since_filter or until_filter:
            timestamp = _parse_iso_timestamp_safe(entry.get("timestamp"))
            if since_filter and (timestamp is None or timestamp < since_filter):
                continue
            if until_filter and (timestamp is None or timestamp >= until_filter):
                continue

        def _value_matches(candidate: Any, expected: set[str]) -> bool:
            if not expected:
                return True
            if candidate is None:
                return False
            return str(candidate).strip().lower() in expected

        if not _value_matches(entry.get("event"), event_filter):
            continue
        if not _value_matches(entry.get("strategy"), strategy_filter):
            continue
        if not _value_matches(entry.get("symbol"), symbol_filter):
            continue
        if not _value_matches(entry.get("status"), status_filter):
            continue
        if not _value_matches(entry.get("side"), side_filter):
            continue
        if not _value_matches(entry.get("environment"), environment_filter):
            continue
        if not _value_matches(entry.get("portfolio"), portfolio_filter):
            continue
        if not _value_matches(entry.get("risk_profile"), risk_filter):
            continue

        filtered.append(entry)

    return filtered


class _InMemorySecretStorage(SecretStorage):
    """Minimalny magazyn sekretów w pamięci na potrzeby lokalnego runtime."""

    def __init__(self) -> None:
        self._storage: Dict[str, str] = {}
        self._lock = threading.Lock()

    def get_secret(self, key: str) -> Optional[str]:
        with self._lock:
            return self._storage.get(key)

    def set_secret(self, key: str, value: str) -> None:
        with self._lock:
            self._storage[key] = value

    def delete_secret(self, key: str) -> None:
        with self._lock:
            self._storage.pop(key, None)


class _ValueHolder:
    def __init__(self, value: str) -> None:
        self._value = value

    def get(self) -> str:
        return self._value


class _Emitter:
    """Prosty emitter obsługujący metody wymagane przez AutoTrader."""

    def __init__(self) -> None:
        self._handlers: Dict[str, list[Callable[..., Any]]] = {}
        self._lock = threading.Lock()

    def on(self, event: str, callback: Callable[..., Any], *, tag: str | None = None) -> None:  # noqa: D401
        del tag
        with self._lock:
            self._handlers.setdefault(event, []).append(callback)

    def off(self, event: str, *, tag: str | None = None) -> None:
        del tag
        with self._lock:
            self._handlers.pop(event, None)

    def emit(self, event: str, **payload: Any) -> None:
        with self._lock:
            handlers = list(self._handlers.get(event, ()))
        for handler in handlers:
            try:
                handler(**payload)
            except Exception:  # pragma: no cover - diagnostyczne logowanie
                _LOGGER.exception("Emitter handler for %s failed", event)


@dataclass(slots=True)
class _StreamSubscription:
    stream: Any
    created_at: float = field(default_factory=time.monotonic)
    last_access: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    exhausted: bool = False
    timeout_mode: str = "none"

    def log(self, message: str, *args: Any, level: int = logging.INFO, **kwargs: Any) -> None:
        numeric_level: int
        if isinstance(level, str):
            candidate = logging.getLevelName(level.upper())
            numeric_level = candidate if isinstance(candidate, int) else logging.INFO
        else:
            numeric_level = int(level)
        extras = kwargs.pop("extra", None)
        if extras is None:
            extras = {}
        else:
            extras = dict(extras)
        component = kwargs.pop("component", None)
        if component is not None:
            extras.setdefault("component", component)
        _LOGGER.log(numeric_level, message, *args, extra=extras or None, **kwargs)


class DefaultAlertRouterStub:
    """Minimalny router alertów używany, gdy bootstrap nie dostarczył instancji."""

    def register(self, channel: Any) -> None:  # pragma: no cover - brak kanałów w stubie
        del channel

    def register_channel(self, channel: Any) -> None:  # pragma: no cover - alias zgodności
        self.register(channel)

    def dispatch(self, message: AlertMessage) -> None:  # pragma: no cover - stub
        del message

    def health_snapshot(self) -> Mapping[str, Mapping[str, object]]:
        return {}


class _GuiStub:
    """Minimalna implementacja interfejsu GUI wykorzystywana przez AutoTrader."""

    def __init__(
        self, timeframe: str, ai_manager: Any | None, portfolio_manager: Any | None
    ) -> None:
        self.timeframe_var = _ValueHolder(timeframe)
        self._demo = True
        self.ai_mgr = ai_manager
        self.portfolio_manager = portfolio_manager
        self.portfolio_mgr = portfolio_manager

    def is_demo_mode_active(self) -> bool:
        return self._demo


class _AutoTraderMarketDataProvider:
    """Dostarcza dane OHLCV dla AutoTradera korzystając z lokalnego źródła."""

    def __init__(self, data_source: Any) -> None:
        self._data_source = data_source

    def get_historical(self, symbol: str, timeframe: str, limit: int = 256) -> pd.DataFrame:
        interval = (timeframe or "1h").strip() or "1h"
        try:
            window_ms = interval_to_milliseconds(interval)
        except Exception:
            window_ms = interval_to_milliseconds("1h")
        end_ms = int(time.time() * 1000)
        start_ms = max(0, end_ms - window_ms * max(limit + 5, 10))
        request = OHLCVRequest(
            symbol=symbol, interval=interval, start=start_ms, end=end_ms, limit=limit
        )
        response = self._data_source.fetch_ohlcv(request)
        columns = tuple(response.columns or _DEFAULT_COLUMNS)
        if "timestamp" not in {name.lower() for name in columns}:
            columns = tuple(_DEFAULT_COLUMNS)
        frame = pd.DataFrame(response.rows, columns=columns)
        if "timestamp" in frame.columns:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
            frame = frame.set_index("timestamp")
        return frame[
            [
                column
                for column in ("open", "high", "low", "close", "volume")
                if column in frame.columns
            ]
        ]


class _AutoTraderStub:
    """Minimalny substytut AutoTradera uruchamiający kontroler w tle."""

    def __init__(
        self,
        emitter: Any,
        gui: Any,
        symbol_getter: Callable[[], str],
        *_,
        controller_runner: Any | None = None,
        auto_trade_interval_s: float = 5.0,
        **__,
    ) -> None:
        self.emitter = emitter
        self.gui = gui
        self.symbol_getter = symbol_getter
        self._runner = controller_runner
        self._runner_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.auto_trade_interval_s = float(auto_trade_interval_s)
        self.enable_auto_trade = True
        self._auto_trade_user_confirmed = False

    def configure_controller_runner(
        self, runner: Any | None = None, *, factory: Callable[[], Any] | None = None
    ) -> None:
        if runner is not None:
            with self._runner_lock:
                self._runner = runner
        elif factory is not None:
            try:
                candidate = factory()
            except Exception:  # pragma: no cover - diagnostyka fabryki
                _LOGGER.debug("AutoTrader stub factory failed", exc_info=True)
                return
            with self._runner_lock:
                self._runner = candidate

    def start(self) -> None:
        self.enable_auto_trade = True

    def confirm_auto_trade(self, flag: bool) -> None:
        self._auto_trade_user_confirmed = bool(flag)
        if flag:
            self._start_thread()
        else:
            self._stop_thread()

    def stop(self) -> None:
        self._stop_thread()

    def _start_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="autotrader-stub", daemon=True)
        self._thread.start()

    def _stop_thread(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def _run_loop(self) -> None:
        interval = max(0.5, float(self.auto_trade_interval_s))
        while not self._stop_event.is_set():
            with self._runner_lock:
                runner = self._runner
            if runner is not None:
                try:
                    runner.run_once()
                except Exception:  # pragma: no cover - diagnostyka cyklu
                    _LOGGER.debug("AutoTrader stub cycle failed", exc_info=True)
            if self._stop_event.wait(interval):
                break


def _sanitize_core_config(
    core_config: CoreConfig,
    environment_name: str,
    *,
    strategy_override: str | None = None,
    controller_override: str | None = None,
) -> CoreConfig:
    sanitized = deepcopy(core_config)
    environment = sanitized.environments.get(environment_name)
    if environment is None:
        return sanitized

    sanitized.environments = {environment_name: environment}

    risk_profile_name = getattr(environment, "risk_profile", None)
    if risk_profile_name and risk_profile_name in sanitized.risk_profiles:
        sanitized.risk_profiles = {risk_profile_name: sanitized.risk_profiles[risk_profile_name]}
    else:
        sanitized.risk_profiles = dict(sanitized.risk_profiles)

    required_buckets: set[str] = set()
    for profile in sanitized.risk_profiles.values():
        required_buckets.update(getattr(profile, "instrument_buckets", ()) or ())

    default_universe = getattr(environment, "instrument_universe", None)
    required_universes: set[str] = set()
    if default_universe:
        required_universes.add(default_universe)

    for bucket_name in required_buckets:
        bucket = sanitized.instrument_buckets.get(bucket_name)
        if bucket is None:
            continue
        universe = getattr(bucket, "universe", None)
        if universe:
            required_universes.add(universe)

    sanitized.instrument_universes = {
        name: sanitized.instrument_universes[name]
        for name in required_universes
        if name in sanitized.instrument_universes
    }

    sanitized.instrument_buckets = {
        name: bucket
        for name, bucket in sanitized.instrument_buckets.items()
        if name in required_buckets
        or getattr(bucket, "universe", None) in sanitized.instrument_universes
        or getattr(bucket, "universe", None) is None
    }

    adapter_settings = getattr(environment, "adapter_settings", None)
    if isinstance(adapter_settings, MutableMapping):
        paper_settings = adapter_settings.get("paper_trading")
        if isinstance(paper_settings, MutableMapping):
            default_market = paper_settings.get("default_market")
            if isinstance(default_market, MutableMapping):
                default_market["min_notional"] = 0.0
            per_symbol = paper_settings.get("per_symbol")
            if isinstance(per_symbol, MutableMapping):
                for overrides in per_symbol.values():
                    if isinstance(overrides, MutableMapping):
                        overrides["min_notional"] = 0.0

    required_strategies: set[str] = set()
    default_strategy = getattr(environment, "default_strategy", None)
    if default_strategy:
        required_strategies.add(default_strategy)
    if strategy_override:
        required_strategies.add(strategy_override)

    if required_strategies:
        sanitized.strategies = {
            name: sanitized.strategies[name]
            for name in required_strategies
            if name in sanitized.strategies
        }
        sanitized.strategy_definitions = {
            name: definition
            for name, definition in sanitized.strategy_definitions.items()
            if name in required_strategies
        } or dict(sanitized.strategy_definitions)
    else:
        sanitized.strategies = dict(sanitized.strategies)
        sanitized.strategy_definitions = dict(sanitized.strategy_definitions)

    required_controllers: set[str] = set()
    default_controller = getattr(environment, "default_controller", None)
    if default_controller:
        required_controllers.add(default_controller)
    if controller_override:
        required_controllers.add(controller_override)
    if required_controllers:
        sanitized.runtime_controllers = {
            name: sanitized.runtime_controllers[name]
            for name in required_controllers
            if name in sanitized.runtime_controllers
        }
    else:
        sanitized.runtime_controllers = dict(sanitized.runtime_controllers)

    sanitized.metrics_service = None
    sanitized.live_routing = None
    sanitized.coverage_monitoring = None
    if getattr(sanitized, "license", None) is not None:
        try:
            sanitized.license.license_keys_path = None
            sanitized.license.fingerprint_keys_path = None
        except AttributeError:
            sanitized.license = None
    return sanitized


def _detect_version() -> str:
    try:
        import importlib.metadata as metadata  # type: ignore

        return metadata.version("bot-core")
    except Exception:
        pass
    try:
        import tomllib  # type: ignore

        content = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
        project = content.get("project")
        if isinstance(project, Mapping):
            version = project.get("version")
            if isinstance(version, str) and version.strip():
                return version.strip()
    except Exception:
        pass
    return os.environ.get("BOTCORE_VERSION", "dev")


def _detect_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return None
    commit = result.stdout.strip()
    return commit or None


@dataclass(slots=True)
class LocalRuntimeContext:
    """Przechowuje zainicjalizowane komponenty runtime potrzebne serwerowi gRPC."""

    config: RuntimeAppConfig
    entrypoint: RuntimeEntrypointConfig
    config_path: Path
    pipeline: DailyTrendPipeline
    trading_controller: Any
    runner: DailyTrendRealtimeRunner
    auto_trader: Any
    secret_manager: SecretManager
    cloud_health_headers: dict[str, str] = field(default_factory=dict)
    alert_router: Any | None = None
    risk_store: RiskSnapshotStore | None = None
    risk_builder: RiskSnapshotBuilder | None = None
    risk_publisher: RiskSnapshotPublisher | None = None
    metrics_registry: Any | None = None
    strategy_presets_dir: Path = field(default_factory=lambda: Path("var/runtime/presets"))
    version: str = field(default_factory=_detect_version)
    git_commit: str | None = field(default_factory=_detect_git_commit)
    started_at: datetime = field(default_factory=_now_utc)
    auth_token: str | None = None
    portfolio_snapshot: AccountSnapshot | None = None
    prometheus_exporter: LocalPrometheusExporter | None = None
    alert_sink_token: str | None = None
    marketplace_repository: PresetRepository | None = None
    marketplace_signing_keys: Mapping[str, bytes] = field(default_factory=dict)
    marketplace_trust_policy: MarketplaceTrustPolicy | None = None
    marketplace_environment: str = "development"
    marketplace_allow_unsigned: bool = False
    marketplace_enabled: bool = True
    auto_mode_alerts: MutableMapping[str, Any] = field(default_factory=dict)
    adaptive_learner: AdaptiveStrategyLearner | None = None
    retrain_scheduler: LocalRetrainScheduler | None = None
    cloud_orchestrator: Any | None = None
    _started: bool = field(default=False, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _lifecycle_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _close_requested: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    _startup_cancellation: StartupGate | None = field(default=None, init=False, repr=False)

    def bind_start_cancellation(self, cancelled: StartupGate) -> None:
        self._startup_cancellation = cancelled

    def _start_cancelled(self) -> bool:
        cancellation = self._startup_cancellation
        return self._close_requested.is_set() or (
            cancellation is not None and cancellation.is_cancelled()
        )

    def request_close(self) -> None:
        self._close_requested.set()

    def start(self, *, auto_confirm: bool = True) -> None:
        with self._lifecycle_lock:
            try:
                self._start(auto_confirm=auto_confirm)
            except StartupCancelled:
                return
            except BaseException:
                self.close()
                raise

    def _start(self, *, auto_confirm: bool) -> None:
        if self._closed:
            raise RuntimeError("Kontekst runtime został zamknięty")
        if self._started or self._start_cancelled():
            return
        startup = self._startup_cancellation or StartupGate()
        if self.prometheus_exporter is not None:
            try:
                startup.run(self.prometheus_exporter.start)
            except OSError:
                _LOGGER.warning("Eksporter Prometheus nie został uruchomiony (port zajęty?)")
                self.prometheus_exporter = None
        if self._start_cancelled():
            return
        if self.risk_publisher is not None:
            try:
                snapshots = startup.run(self.risk_publisher.publish_once)
            except StartupCancelled:
                raise
            except Exception:  # pragma: no cover - diagnostyczne logowanie
                _LOGGER.exception("Initial risk snapshot publication failed")
                snapshots = ()
            if self._start_cancelled():
                return
            if not snapshots and self.risk_store is not None:
                fallback = trading_pb2.RiskState(
                    profile=trading_pb2.RISK_PROFILE_BALANCED,
                    portfolio_value=0.0,
                    current_drawdown=0.0,
                    max_daily_loss=0.0,
                    used_leverage=0.0,
                )
                fallback.generated_at.CopyFrom(_timestamp_from_ms(int(time.time() * 1000)))
                startup.run(self.risk_store.append, fallback, metadata={"source": "fallback"})
            if self._start_cancelled():
                return
            try:
                startup.run(self.risk_publisher.start)
            except StartupCancelled:
                raise
            except Exception:  # pragma: no cover - diagnostyczne logowanie
                _LOGGER.exception("Unable to start RiskSnapshotPublisher thread")
        try:
            startup.run(self.auto_trader.configure_controller_runner, self.runner)
        except StartupCancelled:
            raise
        except Exception:  # pragma: no cover - diagnostyczne logowanie
            _LOGGER.exception("Failed to attach controller runner")
        if self._start_cancelled():
            return
        startup.run(self.auto_trader.start)
        if self._start_cancelled():
            return
        if auto_confirm or getattr(self.entrypoint, "trusted_auto_confirm", False):
            startup.run(self.auto_trader.confirm_auto_trade, True)
        self._started = True

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop()

    def _stop(self) -> None:
        if self.risk_publisher is not None:
            try:
                self.risk_publisher.stop()
            except Exception:  # pragma: no cover
                _LOGGER.debug("RiskSnapshotPublisher stop failed", exc_info=True)
        try:
            self.auto_trader.stop()
        except Exception:  # pragma: no cover
            _LOGGER.debug("AutoTrader stop failed", exc_info=True)
        if self.prometheus_exporter is not None:
            try:
                self.prometheus_exporter.stop()
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug("Błąd podczas zatrzymywania eksportera Prometheus", exc_info=True)
        if self.alert_sink_token:
            try:
                get_alert_dispatcher().unregister(self.alert_sink_token)
            except Exception:  # pragma: no cover - defensywne logowanie
                _LOGGER.debug("Nie udało się wyrejestrować offline alert sink", exc_info=True)
            finally:
                self.alert_sink_token = None
        learner = self.adaptive_learner
        if learner is not None:
            try:
                learner.persist()
            except Exception:  # pragma: no cover - diagnostyka zapisu stanu
                _LOGGER.debug("Nie udało się zapisać stanu adaptive learnera", exc_info=True)
        self._started = False

    def close(self) -> None:
        self.request_close()
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._stop()
            finally:
                close_bootstrap = getattr(self.pipeline.bootstrap, "close", None)
                if callable(close_bootstrap):
                    close_bootstrap()

    def __enter__(self) -> "LocalRuntimeContext":
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()

    def authorize(self, rpc_context: grpc.ServicerContext | None) -> None:
        if self.auth_token is None or rpc_context is None:
            return
        metadata = {key.lower(): value for key, value in rpc_context.invocation_metadata()}
        token = metadata.get("authorization") or metadata.get("x-local-auth")
        if token:
            lowered = token.strip()
            if lowered.lower().startswith("bearer "):
                lowered = lowered[7:].strip()
            token = lowered
        if token != self.auth_token:
            rpc_context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid auth token")

    def refresh_portfolio(self) -> None:
        loader = getattr(self.pipeline.controller, "account_loader", None)
        if not callable(loader):
            return
        try:
            snapshot = loader()
        except Exception:  # pragma: no cover - diagnostyka portfela
            _LOGGER.debug("Nie udało się odświeżyć stanu portfela", exc_info=True)
            return
        if isinstance(snapshot, AccountSnapshot):
            self.portfolio_snapshot = snapshot

    def list_marketplace_presets(self) -> tuple["PresetDocument", ...]:
        if not self.marketplace_enabled or self.marketplace_repository is None:
            return ()
        try:
            documents = self.marketplace_repository.load_all(
                signing_keys=(
                    self.marketplace_signing_keys
                    if self.marketplace_environment != "production"
                    else None
                ),
                trust_policy=self.marketplace_trust_policy,
            )
            if not isinstance(documents, tuple) or not all(
                isinstance(document, PresetDocument) for document in documents
            ):
                raise TypeError("Marketplace repository must return a tuple of preset documents")
            return documents
        except Exception:  # pragma: no cover - diagnostyka presetów
            _LOGGER.debug("Nie udało się odczytać presetów Marketplace", exc_info=True)
            return ()

    def reload_marketplace_presets(self) -> tuple["PresetDocument", ...]:
        documents = self.list_marketplace_presets()
        repo = self.marketplace_repository
        if not self.marketplace_enabled or repo is None:
            return documents
        try:
            DEFAULT_STRATEGY_CATALOG.sync_signed_marketplace(
                repo.root,
                signing_keys=self.marketplace_signing_keys,
                trust_policy=self.marketplace_trust_policy,
                environment=self.marketplace_environment,
                hwid_provider=None,
            )
        except FileNotFoundError:
            return documents
        except Exception:  # pragma: no cover - diagnostyka presetów
            _LOGGER.debug(
                "Aktualizacja katalogu strategii z presetów Marketplace nie powiodła się",
                exc_info=True,
            )
        return documents

    def import_marketplace_preset(
        self, payload: bytes, filename: str | None = None
    ) -> "PresetDocument":
        if self.marketplace_repository is None:
            raise RuntimeError("Marketplace repository not configured")
        document = self.marketplace_repository.import_payload(
            payload,
            filename=filename,
            signing_keys=(
                self.marketplace_signing_keys
                if self.marketplace_environment != "production"
                else None
            ),
            trust_policy=self.marketplace_trust_policy,
            require_signature=not self.marketplace_allow_unsigned,
        )
        self.reload_marketplace_presets()
        return document

    def export_marketplace_preset(
        self, preset_id: str, *, format: str = "json"
    ) -> tuple["PresetDocument", bytes]:
        if self.marketplace_repository is None:
            raise RuntimeError("Marketplace repository not configured")
        document, payload = self.marketplace_repository.export_preset(
            preset_id,
            format=format,
            signing_keys=(
                self.marketplace_signing_keys
                if self.marketplace_environment != "production"
                else None
            ),
            trust_policy=self.marketplace_trust_policy,
        )
        if not isinstance(document, PresetDocument) or not isinstance(payload, bytes):
            raise TypeError("Marketplace export must return a preset document and bytes")
        return document, payload

    def remove_marketplace_preset(self, preset_id: str) -> bool:
        repo = self.marketplace_repository
        if repo is None:
            return False
        removed = repo.remove(preset_id)
        if not isinstance(removed, bool):
            raise TypeError("Marketplace removal must return a boolean")
        if removed:
            self.reload_marketplace_presets()
            return True
        return False

    def get_marketplace_preset(self, preset_id: str) -> "PresetDocument | None":
        repo = self.marketplace_repository
        if repo is None:
            return None
        try:
            document, _ = repo.export_preset(
                preset_id,
                format="json",
                signing_keys=(
                    self.marketplace_signing_keys
                    if self.marketplace_environment != "production"
                    else None
                ),
                trust_policy=self.marketplace_trust_policy,
            )
        except FileNotFoundError:
            return None
        except Exception:  # pragma: no cover - diagnostyka presetów
            _LOGGER.debug("Nie udało się odczytać presetu Marketplace %s", preset_id, exc_info=True)
            return None
        return document

    def activate_marketplace_preset(self, preset_id: str) -> "PresetDocument | None":
        document = self.get_marketplace_preset(preset_id)
        if document is None:
            return None
        self.reload_marketplace_presets()
        return self.get_marketplace_preset(preset_id)

    def emit_alert(
        self,
        *,
        category: str,
        title: str,
        body: str,
        severity: str = "info",
        context: Mapping[str, str] | None = None,
    ) -> None:
        router = self.alert_router
        if router is None:
            return
        payload = {str(k): str(v) for k, v in (context or {}).items()}
        message = AlertMessage(
            category=category,
            title=title,
            body=body,
            severity=severity,
            context=payload,
        )
        try:
            router.dispatch(message)
        except Exception:  # pragma: no cover - alerty nie powinny blokować runtime
            _LOGGER.debug("Nie udało się wysłać alertu", exc_info=True)

    def update_auto_mode_alerts(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Store UI-provided alert preferences for the auto-mode dashboard."""

        try:
            normalised = {str(key): value for key, value in dict(payload).items()}
        except Exception:
            normalised = {}
        self.auto_mode_alerts = normalised
        return dict(self.auto_mode_alerts)

    def save_strategy_preset(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Persist a lightweight strategy preset JSON emitted by the UI builder."""

        directory = self.strategy_presets_dir.expanduser().resolve()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise RuntimeError(f"Nie udało się utworzyć katalogu presetów: {directory!s}") from exc

        preset = dict(payload or {})
        blocks = preset.get("blocks")
        if not isinstance(blocks, Sequence) or not blocks:
            raise ValueError("Preset musi zawierać co najmniej jeden blok strategii")

        sanitised_blocks: list[dict[str, Any]] = []
        for entry in blocks:
            if not isinstance(entry, Mapping):
                continue
            block = {
                "type": str(entry.get("type") or "block"),
                "label": str(entry.get("label") or entry.get("type") or ""),
                "params": dict(entry.get("params") or {}),
            }
            sanitised_blocks.append(block)

        if not sanitised_blocks:
            raise ValueError("Nie udało się znormalizować bloków strategii")

        name = str(preset.get("name") or "preset").strip()
        if not name:
            name = "preset"
        slug = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
        if not slug:
            slug = "preset"

        created_at = str(preset.get("created_at") or _now_utc().isoformat())
        supplied_metadata = preset.get("metadata")
        metadata = supplied_metadata if isinstance(supplied_metadata, Mapping) else {}
        preset_record: dict[str, Any] = {
            "id": str(preset.get("id") or uuid.uuid4()),
            "name": name,
            "slug": slug,
            "created_at": created_at,
            "saved_at": _now_utc().isoformat(),
            "runtime_version": self.version,
            "runtime_commit": self.git_commit,
            "blocks": sanitised_blocks,
            "metadata": dict(metadata),
        }

        target = directory / f"{slug}.json"
        counter = 1
        while target.exists():
            target = directory / f"{slug}-{counter:02d}.json"
            counter += 1

        preset_record["slug"] = target.stem

        target.write_text(
            json.dumps(preset_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return {"ok": True, "path": str(target), "name": name}

    def list_strategy_presets(self) -> list[Mapping[str, Any]]:
        directory = self.strategy_presets_dir.expanduser().resolve()
        if not directory.exists():
            return []

        presets: list[Mapping[str, Any]] = []
        try:
            files = sorted(directory.glob("*.json"))
        except Exception:  # pragma: no cover - błędy systemu plików
            _LOGGER.debug("Nie udało się odczytać listy presetów runtime", exc_info=True)
            return []

        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except Exception:  # pragma: no cover - diagnostyka uszkodzonych presetów
                _LOGGER.debug("Nie udało się zdekodować presetu strategii %s", path, exc_info=True)
                continue

            blocks = payload.get("blocks") if isinstance(payload, Mapping) else None
            block_count = len(blocks) if isinstance(blocks, Sequence) else 0
            metadata = (
                payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
            )
            saved_at = payload.get("saved_at") or payload.get("created_at") or ""
            if not saved_at:
                try:
                    saved_at = datetime.fromtimestamp(
                        path.stat().st_mtime, tz=timezone.utc
                    ).isoformat()
                except OSError:  # pragma: no cover - brak dostępu do pliku
                    saved_at = ""

            presets.append(
                {
                    "id": str(payload.get("id") or payload.get("slug") or path.stem),
                    "name": str(payload.get("name") or path.stem),
                    "slug": str(payload.get("slug") or path.stem),
                    "path": str(path),
                    "created_at": str(payload.get("created_at") or ""),
                    "saved_at": str(saved_at),
                    "block_count": block_count,
                    "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
                }
            )

        presets.sort(
            key=lambda entry: (entry.get("saved_at") or "", entry.get("name") or ""), reverse=True
        )
        return presets

    def load_strategy_preset(self, selector: Mapping[str, Any]) -> Mapping[str, Any]:
        directory = self.strategy_presets_dir.expanduser().resolve()
        if not directory.exists():
            raise FileNotFoundError("Katalog presetów strategii nie istnieje")

        selector_map = dict(selector) if isinstance(selector, Mapping) else {}
        path_value = selector_map.get("path")
        candidate: Path | None = None
        if path_value:
            try:
                candidate = Path(path_value).expanduser().resolve()
            except Exception:  # pragma: no cover - błędna ścieżka
                candidate = None
        slug_value = str(
            selector_map.get("slug") or selector_map.get("id") or selector_map.get("name") or ""
        ).strip()

        def _normalise(value: str) -> str:
            return re.sub(r"[^a-z0-9_-]+", "-", value.lower()).strip("-") if value else ""

        normalised_slug = _normalise(slug_value)

        if candidate is None or not candidate.exists():
            for entry in self.list_strategy_presets():
                entry_path = Path(entry.get("path") or "")
                if not entry_path.exists():
                    continue
                entry_slug = _normalise(str(entry.get("slug") or ""))
                entry_id = _normalise(str(entry.get("id") or ""))
                if normalised_slug and normalised_slug not in {entry_slug, entry_id}:
                    continue
                candidate = entry_path
                break

        if candidate is None or not candidate.exists():
            raise FileNotFoundError("Preset strategii nie został znaleziony")

        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Nie udało się wczytać presetu: {candidate!s}") from exc

        if not isinstance(payload, dict):
            raise RuntimeError(f"Preset strategii musi być obiektem JSON: {candidate!s}")
        payload.setdefault("path", str(candidate))
        payload.setdefault("slug", candidate.stem)
        return payload

    def delete_strategy_preset(self, selector: Mapping[str, Any]) -> Mapping[str, Any]:
        directory = self.strategy_presets_dir.expanduser().resolve()
        if not directory.exists():
            raise FileNotFoundError("Katalog presetów strategii nie istnieje")

        selector_map = dict(selector) if isinstance(selector, Mapping) else {}
        path_value = selector_map.get("path")
        candidate: Path | None = None
        if path_value:
            try:
                candidate = Path(path_value).expanduser().resolve()
            except Exception:  # pragma: no cover - błędna ścieżka
                candidate = None

        slug_value = str(
            selector_map.get("slug") or selector_map.get("id") or selector_map.get("name") or ""
        ).strip()

        def _normalise(value: str) -> str:
            return re.sub(r"[^a-z0-9_-]+", "-", value.lower()).strip("-") if value else ""

        normalised_slug = _normalise(slug_value)

        if candidate is None or not candidate.exists():
            for entry in self.list_strategy_presets():
                entry_path = Path(entry.get("path") or "")
                if not entry_path.exists():
                    continue
                entry_slug = _normalise(str(entry.get("slug") or ""))
                entry_id = _normalise(str(entry.get("id") or ""))
                if normalised_slug and normalised_slug not in {entry_slug, entry_id}:
                    continue
                candidate = entry_path
                break

        if candidate is None or not candidate.exists():
            raise FileNotFoundError("Preset strategii nie został znaleziony")

        try:
            candidate.unlink()
        except FileNotFoundError as exc:
            raise FileNotFoundError("Preset strategii nie został znaleziony") from exc
        except Exception as exc:  # pragma: no cover - błędy systemu plików
            raise RuntimeError(f"Nie udało się usunąć presetu: {candidate!s}") from exc

        return {"ok": True, "path": str(candidate)}

    @property
    def execution_context(self) -> ExecutionContext:
        controller = self.pipeline.controller
        return getattr(controller, "execution_context")

    @property
    def exchange_name(self) -> str:
        return getattr(self.pipeline.bootstrap.environment, "exchange", "").upper()

    @property
    def primary_symbol(self) -> str:
        symbols = getattr(self.pipeline.controller, "symbols", ())
        if not symbols:
            raise RuntimeError("Pipeline controller nie posiada żadnych symboli")
        return str(symbols[0])

    @property
    def metrics_endpoint(self) -> str | None:
        exporter = self.prometheus_exporter
        if exporter is None:
            return None
        endpoint = exporter.metrics_url
        if endpoint is None:
            return None
        if not isinstance(endpoint, str):
            raise TypeError("Metrics endpoint must be a string or None")
        return endpoint


class _CloudHealthMixin:
    def _cloud_health_metadata(self) -> list[tuple[str, str]]:
        headers = getattr(self, "_context", None)
        headers = getattr(headers, "cloud_health_headers", None)
        if not headers:
            return []
        return [(str(key), str(value)) for key, value in headers.items()]

    def _apply_cloud_health_metadata(self, rpc_context) -> None:
        metadata = self._cloud_health_metadata()
        if not metadata or rpc_context is None:
            return
        for method_name in ("send_initial_metadata", "set_trailing_metadata"):
            sender = getattr(rpc_context, method_name, None)
            if callable(sender):
                try:
                    sender(metadata)
                except Exception:  # pragma: no cover - defensywne logowanie
                    _LOGGER.debug(
                        "Nie udało się przesłać metadanych health do klienta", exc_info=True
                    )


class _MarketDataServicer(_CloudHealthMixin, trading_pb2_grpc.MarketDataServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context
        self._lock = threading.Lock()
        self._synthetic_state: Dict[str, float] = {}

    def _resolve_metadata(self, symbol: str) -> MarketMetadata | None:
        service = getattr(self._context.pipeline, "execution_service", None)
        markets: Mapping[str, MarketMetadata] | None = getattr(service, "_markets", None)
        if isinstance(markets, Mapping):
            return markets.get(symbol)
        return None

    def _build_instrument(
        self, symbol: str, metadata: MarketMetadata | None
    ) -> trading_pb2.Instrument:
        exchange = self._context.exchange_name or "PAPER"
        base = metadata.base_asset if metadata is not None else symbol.split("/")[0]
        quote = metadata.quote_asset if metadata is not None else symbol.split("/")[-1]
        venue = symbol.replace("/", "").replace("-", "").replace(":", "")
        return trading_pb2.Instrument(
            exchange=exchange,
            symbol=symbol,
            venue_symbol=venue,
            quote_currency=str(quote).upper(),
            base_currency=str(base).upper(),
        )

    def _normalize_rows(
        self,
        rows: Sequence[Sequence[float]],
        symbol: str,
        interval: str,
        limit: int,
        metadata: MarketMetadata | None,
    ) -> Sequence[Sequence[float]]:
        if rows:
            return rows
        last_price = self._synthetic_state.get(symbol, 100.0)
        try:
            step_ms = interval_to_milliseconds(interval)
        except Exception:
            step_ms = interval_to_milliseconds("1m")
        generated: list[list[float]] = []
        current_time = int(time.time() * 1000) - step_ms * limit
        for _ in range(max(limit, 1)):
            current_time += step_ms
            open_price = last_price
            close_price = last_price * 1.0005
            high_price = max(open_price, close_price) * 1.0005
            low_price = min(open_price, close_price) * 0.9995
            volume = 1.0
            generated.append(
                [
                    float(current_time),
                    float(open_price),
                    float(high_price),
                    float(low_price),
                    float(close_price),
                    float(volume),
                ]
            )
            last_price = close_price
        self._synthetic_state[symbol] = last_price
        return generated

    def GetOhlcvHistory(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        symbol = (
            request.instrument.symbol
            or request.instrument.venue_symbol
            or self._context.primary_symbol
        )
        metadata = self._resolve_metadata(symbol)
        default_interval = getattr(self._context.pipeline.controller, "interval", "1h")
        interval = _interval_from_iso(
            request.granularity if request.HasField("granularity") else None,
            default_interval,
        )
        limit = request.limit or 250
        end_ms = _ms_from_timestamp(request.end_time if request.HasField("end_time") else None)
        if end_ms is None:
            end_ms = int(time.time() * 1000)
        start_ms = _ms_from_timestamp(
            request.start_time if request.HasField("start_time") else None
        )
        if start_ms is None:
            try:
                window_ms = interval_to_milliseconds(interval)
            except Exception:
                window_ms = interval_to_milliseconds("1h")
            start_ms = end_ms - window_ms * max(limit, 1)
        request_payload = OHLCVRequest(
            symbol=symbol, interval=interval, start=int(start_ms), end=int(end_ms), limit=int(limit)
        )
        response = self._context.pipeline.data_source.fetch_ohlcv(request_payload)
        columns = tuple(response.columns or _DEFAULT_COLUMNS)
        indices: MutableMapping[str, int] = {name.lower(): idx for idx, name in enumerate(columns)}
        rows = self._normalize_rows(response.rows, symbol, interval, limit, metadata)
        granularity_iso = _iso_from_interval(interval)
        candles: list[trading_pb2.OhlcvCandle] = []
        sequence = 0
        for row in rows[-limit:]:
            sequence += 1
            timestamp_ms = float(row[indices.get("timestamp", 0)])
            candle = trading_pb2.OhlcvCandle(
                instrument=self._build_instrument(symbol, metadata),
                open=float(row[indices.get("open", 1)]),
                high=float(row[indices.get("high", 2)]),
                low=float(row[indices.get("low", 3)]),
                close=float(row[indices.get("close", 4)]),
                volume=float(row[indices.get("volume", 5)]),
                closed=True,
                sequence=sequence,
            )
            candle.open_time.CopyFrom(_timestamp_from_ms(int(timestamp_ms)))
            candle.granularity.iso8601_duration = granularity_iso
            candles.append(candle)
        return trading_pb2.GetOhlcvHistoryResponse(candles=candles, has_more=False)

    def StreamOhlcv(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        history_request = trading_pb2.GetOhlcvHistoryRequest()
        history_request.instrument.CopyFrom(request.instrument)
        if request.HasField("granularity"):
            history_request.granularity.CopyFrom(request.granularity)
        history = self.GetOhlcvHistory(history_request, context)
        if not history.candles:
            return
        snapshot = trading_pb2.StreamOhlcvSnapshot(candles=history.candles)
        update = trading_pb2.StreamOhlcvUpdate(snapshot=snapshot)
        yield update
        # emit a short series of incremental updates for consumers exercising streaming APIs
        for candle in history.candles[-3:]:
            increment = trading_pb2.StreamOhlcvIncrement(candle=candle)
            yield trading_pb2.StreamOhlcvUpdate(increment=increment)

    def ListTradableInstruments(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        requested_exchange = (request.exchange or "").strip().upper()
        context_exchange = (self._context.exchange_name or "PAPER").upper()
        if requested_exchange and requested_exchange != context_exchange:
            return trading_pb2.ListTradableInstrumentsResponse(instruments=[])
        service = getattr(self._context.pipeline, "execution_service", None)
        markets: Mapping[str, MarketMetadata] | None = getattr(service, "_markets", None)
        instruments: list[trading_pb2.TradableInstrumentMetadata] = []
        if isinstance(markets, Mapping):
            for symbol, metadata in markets.items():
                instrument = self._build_instrument(symbol, metadata)
                entry = trading_pb2.TradableInstrumentMetadata(
                    instrument=instrument,
                    price_step=float(metadata.tick_size or 0.0),
                    amount_step=float(metadata.step_size or 0.0),
                    min_notional=float(metadata.min_notional or 0.0),
                    min_amount=float(metadata.min_quantity or 0.0),
                )
                instruments.append(entry)
        return trading_pb2.ListTradableInstrumentsResponse(instruments=instruments)


class _OrderServicer(_CloudHealthMixin, trading_pb2_grpc.OrderServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context
        self._lock = threading.Lock()

    def _map_side(self, side: int) -> str:
        sides: dict[int, str] = {
            trading_pb2.ORDER_SIDE_BUY: "buy",
            trading_pb2.ORDER_SIDE_SELL: "sell",
        }
        return sides.get(side, "buy")

    def _map_type(self, order_type: int) -> str:
        order_types: dict[int, str] = {
            trading_pb2.ORDER_TYPE_MARKET: "market",
            trading_pb2.ORDER_TYPE_LIMIT: "limit",
            trading_pb2.ORDER_TYPE_STOP_MARKET: "stop_market",
            trading_pb2.ORDER_TYPE_STOP_LIMIT: "stop_limit",
        }
        return order_types.get(order_type, "market")

    def _map_tif(self, tif: int) -> str | None:
        time_in_force: dict[int, str] = {
            trading_pb2.TIME_IN_FORCE_GTC: "GTC",
            trading_pb2.TIME_IN_FORCE_GTD: "GTD",
            trading_pb2.TIME_IN_FORCE_IOC: "IOC",
            trading_pb2.TIME_IN_FORCE_FOK: "FOK",
        }
        return time_in_force.get(tif)

    def SubmitOrder(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        symbol = (
            request.instrument.symbol
            or request.instrument.venue_symbol
            or self._context.primary_symbol
        )
        execution_service: ExecutionService = self._context.pipeline.execution_service
        client_order_id = (request.client_order_id or "").strip() or f"svc-{uuid.uuid4().hex}"
        order_request = OrderRequest(
            symbol=symbol,
            side=self._map_side(request.side),
            quantity=float(request.quantity or 0.0),
            order_type=self._map_type(request.type),
            price=float(request.price) if request.price else None,
            time_in_force=self._map_tif(request.time_in_force),
            client_order_id=client_order_id,
            metadata={"source": "grpc", "client_order_id": client_order_id},
        )
        context_model = self._context.execution_context
        try:
            with self._lock:
                result = execution_service.execute(order_request, context_model)
        except Exception as exc:
            violation = trading_pb2.OrderConstraintViolation(code="error", message=str(exc))
            self._context.emit_alert(
                category="execution.order",
                title="Zlecenie odrzucone",
                body=str(exc),
                severity="error",
                context={"symbol": symbol, "side": order_request.side},
            )
            return trading_pb2.SubmitOrderResponse(
                status=trading_pb2.ORDER_STATUS_REJECTED, violations=[violation]
            )
        self._context.refresh_portfolio()
        return trading_pb2.SubmitOrderResponse(
            order_id=result.order_id,
            external_order_id=str(result.raw_response.get("exchange_order_id", ""))
            if isinstance(getattr(result, "raw_response", None), Mapping)
            else "",
            status=trading_pb2.ORDER_STATUS_ACCEPTED,
        )

    def CancelOrder(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        execution_service: ExecutionService = self._context.pipeline.execution_service
        try:
            with self._lock:
                execution_service.cancel(request.order_id, self._context.execution_context)
        except Exception as exc:
            self._context.emit_alert(
                category="execution.order",
                title="Anulowanie zlecenia nie powiodło się",
                body=str(exc),
                severity="warning",
                context={"order_id": request.order_id},
            )
            return trading_pb2.CancelOrderResponse(
                status=trading_pb2.ORDER_STATUS_REJECTED,
                message=str(exc),
            )
        return trading_pb2.CancelOrderResponse(status=trading_pb2.ORDER_STATUS_ACCEPTED)


class _RiskServicer(_CloudHealthMixin, trading_pb2_grpc.RiskServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        if context.risk_store is None:
            raise RuntimeError("Risk store is not configured")
        self._context = context
        self._store = context.risk_store

    def GetRiskState(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        return self._store.latest()

    def StreamRiskState(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        for snapshot in self._store.history():
            yield snapshot
        queue = self._store.register()
        try:
            while True:
                if context is not None and not getattr(context, "is_active", lambda: True)():
                    return
                try:
                    snapshot = queue.get(timeout=0.5)
                except Exception:
                    continue
                yield snapshot
        finally:
            self._store.unregister(queue)


class _MetricsServicer(_CloudHealthMixin, trading_pb2_grpc.MetricsServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context

    def StreamMetrics(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        snapshot = trading_pb2.MetricsSnapshot(
            generated_at=_timestamp_from_ms(int(time.time() * 1000)),
            event_to_frame_p95_ms=0.0,
            fps=0.0,
            cpu_utilization=0.0,
            gpu_utilization=0.0,
            ram_megabytes=0.0,
            dropped_frames=0,
            processed_messages_per_second=0,
            notes="local-runtime",
        )
        yield snapshot

    def PushMetrics(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        del request, context
        return trading_pb2.MetricsAck(accepted=True)


class _RuntimeServicer(_CloudHealthMixin, trading_pb2_grpc.RuntimeServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context

    def _export_records(self, limit: int | None = None) -> list[Mapping[str, Any]]:
        exporter = getattr(self._context.auto_trader, "export_decision_journal", None)
        if callable(exporter):
            try:
                if limit is None:
                    records = exporter()
                else:
                    records = exporter(limit=limit)
            except TypeError:
                # Część implementacji spodziewa się parametru pozycyjnego ``limit``.
                try:
                    records = exporter(limit)  # type: ignore[misc]
                except Exception:  # pragma: no cover - diagnostyczne logowanie
                    _LOGGER.debug(
                        "Publiczny eksport decision journal zgłosił wyjątek",
                        exc_info=True,
                    )
                    records = None
            except Exception:  # pragma: no cover - diagnostyczne logowanie
                _LOGGER.debug(
                    "Nie udało się uzyskać decision journal przez publiczny eksport",
                    exc_info=True,
                )
                records = None

            if isinstance(records, IterableABC):
                normalized: list[Mapping[str, Any]] = []
                for entry in records:
                    if isinstance(entry, Mapping):
                        normalized.append(_normalize_decision_record(entry))
                return normalized
        journal = getattr(self._context.auto_trader, "_decision_journal", None)
        return _export_decision_records(journal)

    @staticmethod
    def _record_from_mapping(entry: Mapping[str, Any]) -> trading_pb2.DecisionRecordEntry:
        record = trading_pb2.DecisionRecordEntry()
        for key, value in _serialize_decision_mapping(entry).items():
            record.fields[key] = value
        return record

    @staticmethod
    def _filters_to_mapping(filters) -> Mapping[str, Any]:
        if filters is None:
            return {}

        mapping: dict[str, Any] = {}

        def _assign(keys: tuple[str, ...], values: Iterable[str]) -> None:
            normalized = [str(value).strip() for value in values if str(value).strip()]
            if not normalized:
                return
            payload: Any = normalized if len(normalized) > 1 else normalized[0]
            for key in keys:
                mapping[key] = payload

        _assign(("event", "events"), getattr(filters, "events", ()))
        _assign(("strategy", "strategies"), getattr(filters, "strategies", ()))
        _assign(("symbol", "symbols"), getattr(filters, "symbols", ()))
        _assign(("status", "statuses"), getattr(filters, "statuses", ()))
        _assign(("side", "sides"), getattr(filters, "sides", ()))
        _assign(("environment",), getattr(filters, "environments", ()))
        _assign(("portfolio",), getattr(filters, "portfolios", ()))
        _assign(("risk_profile", "riskProfile"), getattr(filters, "risk_profiles", ()))

        def _timestamp_to_iso(ts: timestamp_pb2.Timestamp | None) -> str | None:
            if ts is None:
                return None
            if ts.seconds == 0 and ts.nanos == 0:
                return None
            dt = ts.ToDatetime()
            if not isinstance(dt, datetime):
                raise TypeError("Protobuf timestamp must convert to a datetime")
            return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")

        since = None
        until = None
        if hasattr(filters, "HasField"):
            if filters.HasField("since"):
                since = _timestamp_to_iso(getattr(filters, "since"))
            if filters.HasField("until"):
                until = _timestamp_to_iso(getattr(filters, "until"))
        else:
            since = _timestamp_to_iso(getattr(filters, "since", None))
            until = _timestamp_to_iso(getattr(filters, "until", None))

        if since:
            mapping["since"] = since
        if until:
            mapping["until"] = until

        return mapping

    @staticmethod
    def _normalize_cycle_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
        if not isinstance(metrics, Mapping):
            return {}
        normalized: dict[str, float] = {}
        for key, value in metrics.items():
            if value is None:
                continue
            try:
                normalized[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return normalized

    def _collect_cycle_metrics(self) -> dict[str, float]:
        auto_trader = getattr(self._context, "auto_trader", None)
        if auto_trader is None:
            return {}

        public_metrics = getattr(auto_trader, "get_cycle_metrics", None)
        if callable(public_metrics):
            try:
                normalized = self._normalize_cycle_metrics(public_metrics())
            except Exception:  # pragma: no cover - diagnostyka metryk cyklu
                _LOGGER.debug("Nie udało się uzyskać metryk cyklu z AutoTradera", exc_info=True)
            else:
                if normalized:
                    return normalized

        builder = getattr(auto_trader, "build_auto_mode_snapshot", None)
        if callable(builder):
            try:
                snapshot = builder(include_history=False)
            except TypeError:
                snapshot = builder()
            except Exception:  # pragma: no cover - diagnostyka snapshotu
                _LOGGER.debug("Nie udało się zbudować snapshotu automode dla metryk", exc_info=True)
            else:
                metrics_section = {}
                if isinstance(snapshot, Mapping):
                    metrics_section = snapshot.get("metrics", {})
                normalized = self._normalize_cycle_metrics(
                    metrics_section if isinstance(metrics_section, Mapping) else None
                )
                if normalized:
                    return normalized

        return {}

    def _build_cycle_metrics_message(self) -> trading_pb2.DecisionCycleMetrics | None:
        metrics = self._collect_cycle_metrics()
        if not metrics:
            return None
        message = trading_pb2.DecisionCycleMetrics()
        latency_fields = {
            "cycle_latency_p50_ms": "cycle_latency_p50_ms",
            "cycle_latency_p95_ms": "cycle_latency_p95_ms",
        }
        for key, value in metrics.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            message.values[key] = numeric
            attr = latency_fields.get(key)
            if attr is not None and hasattr(message, attr):
                setattr(message, attr, numeric)
        return message

    def _attach_cycle_metrics(
        self,
        message,
        metrics_message: trading_pb2.DecisionCycleMetrics | None = None,
    ) -> None:
        if metrics_message is None:
            metrics_message = self._build_cycle_metrics_message()
        if metrics_message is None:
            return
        try:
            message.cycle_metrics.CopyFrom(metrics_message)
        except AttributeError:  # pragma: no cover - brak pola w komunikacie
            return

    @staticmethod
    def _sleep_with_context(duration: float, context) -> None:
        if duration <= 0.0:
            return
        deadline = time.monotonic() + duration
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if context is not None and hasattr(context, "is_active"):
                try:
                    if not context.is_active():
                        return
                except Exception:  # pragma: no cover - defensywne
                    return
            time.sleep(min(0.25, remaining))

    def StreamDecisions(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        poll_interval = request.poll_interval_seconds
        if poll_interval <= 0.0:
            poll_interval = 1.0
        poll_interval = max(0.25, min(poll_interval, 5.0))
        limit = int(request.limit or 0)
        cursor = 0
        skip_snapshot = bool(request.skip_snapshot)
        first_iteration = True

        while True:
            metrics_message = self._build_cycle_metrics_message()
            if context is not None and hasattr(context, "is_active"):
                try:
                    if not context.is_active():
                        return
                except Exception:  # pragma: no cover - defensywne
                    return

            records = self._export_records()
            total = len(records)
            if first_iteration and skip_snapshot:
                cursor = total
            if total < cursor:
                cursor = 0
                skip_snapshot = False
                first_iteration = False
                continue

            if not skip_snapshot:
                snapshot_records = records
                if limit > 0 and total > limit:
                    snapshot_records = records[-limit:]
                if snapshot_records:
                    snapshot_msg = trading_pb2.StreamDecisionsSnapshot()
                    for entry in snapshot_records:
                        snapshot_msg.records.append(self._record_from_mapping(entry))
                    update = trading_pb2.StreamDecisionsUpdate(snapshot=snapshot_msg)
                    self._attach_cycle_metrics(update, metrics_message)
                    yield update
                skip_snapshot = True
                cursor = total
            else:
                if total > cursor:
                    for entry in records[cursor:]:
                        increment = trading_pb2.StreamDecisionsIncrement(
                            record=self._record_from_mapping(entry)
                        )
                        update = trading_pb2.StreamDecisionsUpdate(increment=increment)
                        self._attach_cycle_metrics(update, metrics_message)
                        yield update
                    cursor = total

            first_iteration = False
            self._sleep_with_context(poll_interval, context)

    def ListDecisions(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        limit = int(getattr(request, "limit", 0) or 0)
        cursor = int(getattr(request, "cursor", 0) or 0)
        if cursor < 0:
            cursor = 0

        records = self._export_records()
        filters = self._filters_to_mapping(getattr(request, "filters", None))
        filtered = _filter_decision_records(
            records, filters if isinstance(filters, Mapping) else None
        )

        total = len(filtered)
        start_index = min(cursor, total)
        if limit and limit > 0:
            end_index = min(total, start_index + limit)
        else:
            end_index = total

        response = trading_pb2.ListDecisionsResponse()
        for entry in filtered[start_index:end_index]:
            response.records.append(self._record_from_mapping(entry))
        response.cursor = end_index
        response.total = total
        response.has_more = end_index < total
        self._attach_cycle_metrics(response)
        return response


class _HealthServicer(_CloudHealthMixin, trading_pb2_grpc.HealthServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context

    def Check(self, request, context):  # noqa: N802
        self._context.authorize(context)
        del request
        self._apply_cloud_health_metadata(context)
        response = trading_pb2.HealthCheckResponse(
            version=self._context.version,
            git_commit=self._context.git_commit or "unknown",
        )
        response.started_at.CopyFrom(
            _timestamp_from_ms(int(self._context.started_at.timestamp() * 1000))
        )
        snapshot = self._attach_cloud_health(response)
        self._apply_cloud_health_status(snapshot, context)
        return response

    def _attach_cloud_health(
        self, response: trading_pb2.HealthCheckResponse
    ) -> Mapping[str, object] | None:
        orchestrator = getattr(self._context, "cloud_orchestrator", None)
        if orchestrator is None or not hasattr(orchestrator, "health_snapshot"):
            return None

        snapshot = orchestrator.health_snapshot()
        if not isinstance(snapshot, Mapping):
            return None

        cloud_health = trading_pb2.CloudHealthSnapshot()
        status = snapshot.get("status")
        if isinstance(status, str):
            cloud_health.status = status
        updated_at = snapshot.get("updatedAt")
        if isinstance(updated_at, str):
            cloud_health.updated_at = updated_at

        workers = snapshot.get("workers")
        if isinstance(workers, Mapping):
            for name, payload in workers.items():
                if not isinstance(payload, Mapping):
                    continue
                worker_health = trading_pb2.CloudWorkerHealth()
                worker_health.name = str(name)
                worker_health.enabled = bool(payload.get("enabled", False))
                if isinstance(payload.get("lastRunAt"), str):
                    worker_health.last_run_at = str(payload.get("lastRunAt"))
                if isinstance(payload.get("lastError"), str):
                    worker_health.last_error = str(payload.get("lastError"))
                try:
                    worker_health.interval_seconds = int(payload.get("interval") or 0)
                except Exception:
                    worker_health.interval_seconds = 0
                cloud_health.workers.append(worker_health)

        if cloud_health.status or cloud_health.workers:
            response.cloud_health.CopyFrom(cloud_health)
        return snapshot

    def _apply_cloud_health_status(
        self, snapshot: Mapping[str, object] | None, rpc_context
    ) -> None:
        if snapshot is None or rpc_context is None:
            return
        try:
            healthy = bool(snapshot.get("_health"))
            last_error = snapshot.get("_lastError")
            if not healthy and hasattr(rpc_context, "set_code"):
                rpc_context.set_code(grpc.StatusCode.UNAVAILABLE)
                details = "cloud_unhealthy"
                if last_error:
                    details = f"cloud_unhealthy: {last_error}"
                if hasattr(rpc_context, "set_details"):
                    rpc_context.set_details(str(details))
            headers = getattr(self._context, "cloud_health_headers", None)
            if headers and hasattr(rpc_context, "set_trailing_metadata"):
                rpc_context.set_trailing_metadata([(str(k), str(v)) for k, v in headers.items()])
        except Exception:  # pragma: no cover - defensywne logowanie błędów RPC
            _LOGGER.debug("Nie udało się ustawić statusu health w gRPC", exc_info=True)


class _MarketplaceServicer(_CloudHealthMixin, trading_pb2_grpc.MarketplaceServiceServicer):
    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context

    def _build_summary(self, document) -> trading_pb2.MarketplacePresetSummary:
        metadata = document.metadata if isinstance(document.metadata, Mapping) else {}
        profile = str(metadata.get("profile") or metadata.get("risk_profile") or "").strip()
        summary = trading_pb2.MarketplacePresetSummary(
            preset_id=document.preset_id,
            name=str(document.payload.get("name") or document.preset_id or ""),
            version=document.version or "",
            profile=profile,
            signature_verified=document.verification.verified,
            source_path=str(document.path) if document.path else "",
        )
        summary.tags.extend(list(document.tags))
        summary.issues.extend(list(document.issues))
        return summary

    def ListPresets(self, request, context):  # noqa: N802
        del request
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        response = trading_pb2.ListMarketplacePresetsResponse()
        for document in self._context.list_marketplace_presets():
            response.presets.append(self._build_summary(document))
        return response

    def ImportPreset(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        if not request.payload:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "payload is required")
        try:
            document = self._context.import_marketplace_preset(
                bytes(request.payload),
                request.filename or None,
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:  # pragma: no cover - diagnostyka
            context.abort(grpc.StatusCode.INTERNAL, str(exc))
        return trading_pb2.ImportMarketplacePresetResponse(preset=self._build_summary(document))

    def ExportPreset(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        format_value = request.format or "json"
        try:
            document, payload = self._context.export_marketplace_preset(
                request.preset_id,
                format=format_value,
            )
        except FileNotFoundError:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"Preset {request.preset_id} not found",
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:  # pragma: no cover - diagnostyka
            context.abort(grpc.StatusCode.INTERNAL, str(exc))
        extension = "yaml" if format_value.lower().strip() in {"yaml", "yml"} else "json"
        filename = request.preset_id or "preset"
        response = trading_pb2.ExportMarketplacePresetResponse(
            payload=payload,
            filename=f"{filename}.{extension}",
            preset=self._build_summary(document),
            format=format_value or extension,
        )
        return response

    def RemovePreset(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        removed = self._context.remove_marketplace_preset(request.preset_id)
        return trading_pb2.RemoveMarketplacePresetResponse(removed=removed)

    def ActivatePreset(self, request, context):  # noqa: N802
        self._context.authorize(context)
        self._apply_cloud_health_metadata(context)
        document = self._context.activate_marketplace_preset(request.preset_id)
        if document is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"Preset {request.preset_id} not found",
            )
        return trading_pb2.ActivateMarketplacePresetResponse(preset=self._build_summary(document))


def _serialize_timestamp(timestamp: timestamp_pb2.Timestamp) -> int:
    return int(timestamp.seconds) * 1000 + int(timestamp.nanos) // 1_000_000


def _serialize_candle(candle: trading_pb2.OhlcvCandle) -> Mapping[str, Any]:
    return {
        "timestamp_ms": _serialize_timestamp(candle.open_time),
        "open": candle.open,
        "high": candle.high,
        "low": candle.low,
        "close": candle.close,
        "volume": candle.volume,
        "sequence": candle.sequence,
    }


def _serialize_instrument_metadata(
    entry: trading_pb2.TradableInstrumentMetadata,
) -> Mapping[str, Any]:
    instrument = entry.instrument
    return {
        "exchange": instrument.exchange,
        "symbol": instrument.symbol,
        "venue_symbol": instrument.venue_symbol,
        "quote_currency": instrument.quote_currency,
        "base_currency": instrument.base_currency,
        "price_step": entry.price_step,
        "amount_step": entry.amount_step,
        "min_notional": entry.min_notional,
        "min_amount": entry.min_amount,
        "max_amount": entry.max_amount,
        "min_price": entry.min_price,
        "max_price": entry.max_price,
    }


def _serialize_risk_state(state: trading_pb2.RiskState) -> Mapping[str, Any]:
    payload = MessageToDict(state, preserving_proto_field_name=True)
    payload["generated_at_ms"] = _serialize_timestamp(state.generated_at)
    return payload


def _serialize_marketplace_summary(
    summary: trading_pb2.MarketplacePresetSummary,
) -> Mapping[str, Any]:
    return MessageToDict(summary, preserving_proto_field_name=True)


class LocalRuntimeGateway:
    """Small dispatch layer used by the desktop shell JSON bridge."""

    def __init__(self, context: LocalRuntimeContext) -> None:
        self._context = context
        self._market = _MarketDataServicer(context)
        self._order = _OrderServicer(context)
        self._metrics = _MetricsServicer(context)
        self._health = _HealthServicer(context)
        self._risk = _RiskServicer(context) if context.risk_store is not None else None
        self._marketplace = (
            _MarketplaceServicer(context)
            if context.marketplace_repository is not None and context.marketplace_enabled
            else None
        )
        self._auto_trader = getattr(context, "auto_trader", None)

    def dispatch(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        handlers: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = {
            "health.check": self._health_check,
            "market_data.get_ohlcv_history": self._get_ohlcv_history,
            "market_data.stream_ohlcv": self._stream_ohlcv,
            "market_data.list_tradable_instruments": self._list_instruments,
            "risk.get_state": self._get_risk_state,
            "marketplace.list_presets": self._list_marketplace_presets,
            "marketplace.import_preset": self._import_marketplace_preset,
            "marketplace.export_preset": self._export_marketplace_preset,
            "marketplace.remove_preset": self._remove_marketplace_preset,
            "marketplace.activate_preset": self._activate_marketplace_preset,
            "autotrader.get_auto_mode_snapshot": self._get_auto_mode_snapshot,
            "autotrader.toggle_auto_mode": self._toggle_auto_mode,
            "autotrader.update_alert_preferences": self._update_auto_mode_alerts,
            "autotrader.save_strategy_preset": self._save_strategy_preset,
            "autotrader.list_strategy_presets": self._list_strategy_presets,
            "autotrader.load_strategy_preset": self._load_strategy_preset,
            "autotrader.delete_strategy_preset": self._delete_strategy_preset,
            "autotrader.stream_decision_journal": self._stream_decision_journal,
        }
        handler = handlers.get(method)
        if handler is None:
            raise KeyError(f"Unsupported method: {method}")
        return handler(params)

    def _health_check(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        del params
        response = self._health.Check(empty_pb2.Empty(), None)
        payload = MessageToDict(response, preserving_proto_field_name=True)
        payload["started_at_ms"] = _serialize_timestamp(response.started_at)
        return payload

    def _get_ohlcv_history(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        request = trading_pb2.GetOhlcvHistoryRequest()
        instrument = request.instrument
        symbol = str(params.get("symbol") or "").strip() or self._context.primary_symbol
        instrument.symbol = symbol
        instrument.venue_symbol = str(params.get("venue_symbol") or "")
        instrument.exchange = str(params.get("exchange") or "")
        if params.get("granularity"):
            request.granularity.iso8601_duration = str(params.get("granularity"))
        if limit := params.get("limit"):
            request.limit = int(limit)
        if start_ms := params.get("start_ms"):
            request.start_time.CopyFrom(_timestamp_from_ms(int(start_ms)))
        if end_ms := params.get("end_ms"):
            request.end_time.CopyFrom(_timestamp_from_ms(int(end_ms)))
        response = self._market.GetOhlcvHistory(request, None)
        candles = [_serialize_candle(candle) for candle in response.candles]
        return {"candles": candles, "has_more": response.has_more}

    def _stream_ohlcv(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        if params.get("limit"):
            raise ValueError("limit is available only for OHLCV history")
        request = trading_pb2.StreamOhlcvRequest()
        instrument = request.instrument
        instrument.symbol = str(params.get("symbol") or "") or self._context.primary_symbol
        stream = self._market.StreamOhlcv(request, None)
        snapshot: list[Mapping[str, Any]] = []
        updates: list[Mapping[str, Any]] = []
        for update in stream:
            if update.HasField("snapshot"):
                snapshot = [_serialize_candle(c) for c in update.snapshot.candles]
            if update.HasField("increment"):
                updates.append(_serialize_candle(update.increment.candle))
        return {"snapshot": snapshot, "updates": updates}

    def _list_instruments(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        request = trading_pb2.ListTradableInstrumentsRequest()
        if params.get("exchange"):
            request.exchange = str(params["exchange"])
        response = self._market.ListTradableInstruments(request, None)
        instruments = [_serialize_instrument_metadata(entry) for entry in response.instruments]
        return {"instruments": instruments}

    def _get_risk_state(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        del params
        if self._risk is None:
            return {}
        response = self._risk.GetRiskState(trading_pb2.RiskStateRequest(), None)
        return _serialize_risk_state(response)

    def _ensure_marketplace(self) -> _MarketplaceServicer:
        if self._marketplace is None:
            raise RuntimeError("Marketplace is disabled")
        return self._marketplace

    def _list_marketplace_presets(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        del params
        service = self._ensure_marketplace()
        response = service.ListPresets(trading_pb2.ListMarketplacePresetsRequest(), None)
        presets = [_serialize_marketplace_summary(entry) for entry in response.presets]
        return {"presets": presets}

    def _get_auto_mode_snapshot(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        del params
        auto_trader = self._auto_trader
        if auto_trader is None:
            return {
                "automation": {"enabled": False, "running": False},
                "presets": [],
                "alerts": dict(self._context.auto_mode_alerts),
            }

        try:
            snapshot = auto_trader.build_auto_mode_snapshot()
        except Exception:  # pragma: no cover - diagnostyka integracji
            _LOGGER.debug("AutoTrader.build_auto_mode_snapshot failed", exc_info=True)
            snapshot = {}

        automation = snapshot.get("automation") if isinstance(snapshot, Mapping) else {}
        schedule = snapshot.get("schedule") if isinstance(snapshot, Mapping) else {}
        strategy = snapshot.get("strategy") if isinstance(snapshot, Mapping) else {}
        metrics = snapshot.get("metrics") if isinstance(snapshot, Mapping) else {}
        decision_summary = snapshot.get("decision_summary") if isinstance(snapshot, Mapping) else {}
        guardrail_summary = (
            snapshot.get("guardrail_summary") if isinstance(snapshot, Mapping) else {}
        )
        reasons = snapshot.get("reasons") if isinstance(snapshot, Mapping) else []
        controller_history = (
            snapshot.get("controller_history") if isinstance(snapshot, Mapping) else []
        )
        recalibrations = snapshot.get("recalibrations") if isinstance(snapshot, Mapping) else []
        equity_curve = snapshot.get("equity_curve") if isinstance(snapshot, Mapping) else []
        risk_heatmap = snapshot.get("risk_heatmap") if isinstance(snapshot, Mapping) else []
        performance = snapshot.get("performance") if isinstance(snapshot, Mapping) else {}
        performance_window = (
            snapshot.get("performance_window") if isinstance(snapshot, Mapping) else {}
        )
        journal = getattr(auto_trader, "_decision_journal", None)

        if not isinstance(performance, Mapping) or not performance:
            if journal is not None:
                try:
                    performance = aggregate_decision_statistics(journal)
                except Exception:  # pragma: no cover - zabezpieczenie przed błędami danych
                    _LOGGER.debug("aggregate_decision_statistics failed", exc_info=True)
                    performance = {}
            else:
                performance = {}

        if not isinstance(performance_window, Mapping) or not performance_window:
            if journal is not None:
                now_utc = datetime.now(timezone.utc)
                window_start = now_utc - timedelta(hours=24)
                try:
                    performance_window = aggregate_decision_statistics(
                        journal,
                        start=window_start,
                        end=now_utc,
                    )
                except Exception:  # pragma: no cover - zabezpieczenie przed błędami danych
                    _LOGGER.debug("aggregate_decision_statistics window failed", exc_info=True)
                    performance_window = {}
                if isinstance(performance_window, Mapping) and performance_window:
                    performance_window = dict(performance_window)
                    performance_window.setdefault(
                        "window",
                        {
                            "start": window_start.isoformat(),
                            "end": now_utc.isoformat(),
                            "duration_s": int((now_utc - window_start).total_seconds()),
                        },
                    )
                    performance_window.setdefault("label", "last-24h")
            else:
                performance_window = {}

        presets: list[Mapping[str, Any]] = []
        for document in self._context.list_marketplace_presets():
            try:
                preset_id = document.preset_id or document.name or "preset"
            except Exception:
                preset_id = "preset"
            preset_payload: dict[str, Any] = {
                "id": preset_id,
                "name": getattr(document, "name", None) or preset_id,
                "version": getattr(document, "version", None),
                "tags": list(getattr(document, "tags", ())),
                "issues": list(getattr(document, "issues", ())),
                "signatureVerified": getattr(document.verification, "verified", False),
            }
            summary_text = None
            payload = getattr(document, "payload", {})
            if isinstance(payload, Mapping):
                summary_text = payload.get("summary")
                preset_payload["metadata"] = (
                    dict(payload.get("metadata", {}))
                    if isinstance(payload.get("metadata"), Mapping)
                    else {}
                )
            if summary_text:
                preset_payload["summary"] = summary_text
            if getattr(document, "path", None) is not None:
                preset_payload["path"] = str(document.path)
            presets.append(preset_payload)

        response: dict[str, Any] = {
            "timestamp": snapshot.get("timestamp") if isinstance(snapshot, Mapping) else None,
            "automation": automation,
            "schedule": schedule,
            "strategy": strategy,
            "metrics": metrics,
            "decisionSummary": decision_summary,
            "guardrailSummary": guardrail_summary,
            "reasons": reasons,
            "controllerHistory": controller_history,
            "recalibrations": recalibrations,
            "equityCurve": equity_curve,
            "riskHeatmap": risk_heatmap,
            "performance": dict(performance),
            "performanceWindow": dict(performance_window)
            if isinstance(performance_window, Mapping)
            else {},
            "presets": presets,
            "alerts": dict(self._context.auto_mode_alerts),
        }
        return response

    def _toggle_auto_mode(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        auto_trader = self._auto_trader
        if auto_trader is None:
            return {"automation": {"enabled": False, "running": False}}
        enabled = bool(params.get("enabled", True))
        try:
            auto_trader.confirm_auto_trade(enabled)
        except Exception:  # pragma: no cover - diagnostyka
            _LOGGER.debug("AutoTrader.confirm_auto_trade failed", exc_info=True)
        return {"automation": self._get_auto_mode_snapshot({}).get("automation", {})}

    def _update_auto_mode_alerts(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        preferences = params.get("preferences") if isinstance(params, Mapping) else None
        if not isinstance(preferences, Mapping):
            preferences = params
        stored = self._context.update_auto_mode_alerts(
            preferences if isinstance(preferences, Mapping) else {}
        )
        return {"alerts": stored}

    def _save_strategy_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        preset = params.get("preset") if isinstance(params, Mapping) else params
        if not isinstance(preset, Mapping):
            raise ValueError("Parametr 'preset' musi być obiektem JSON")
        return self._context.save_strategy_preset(preset)

    def _list_strategy_presets(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        del params
        presets = [dict(entry) for entry in self._context.list_strategy_presets()]
        return {"presets": presets}

    def _stream_decision_journal(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        auto_trader = self._auto_trader
        journal = (
            getattr(auto_trader, "_decision_journal", None) if auto_trader is not None else None
        )

        def _to_int(value: Any) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0

        limit = _to_int(params.get("limit")) if isinstance(params, Mapping) else 0
        cursor = _to_int(params.get("cursor")) if isinstance(params, Mapping) else 0
        filters = params.get("filters") if isinstance(params, Mapping) else None
        if cursor < 0:
            cursor = 0
        records = _export_decision_records(journal)
        filtered = _filter_decision_records(
            records, filters if isinstance(filters, Mapping) else None
        )
        total = len(filtered)
        start_index = min(cursor, total)
        if limit and limit > 0:
            end_index = min(total, start_index + int(limit))
        else:
            end_index = total
        window = filtered[start_index:end_index]
        payload = [_serialize_decision_mapping(entry) for entry in window]
        return {
            "records": payload,
            "cursor": end_index,
            "total": total,
            "has_more": end_index < total,
        }

    def _load_strategy_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        selector = params if isinstance(params, Mapping) else {}
        try:
            payload = self._context.load_strategy_preset(selector)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        except RuntimeError:
            raise
        return dict(payload)

    def _delete_strategy_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        selector = params if isinstance(params, Mapping) else {}
        try:
            result = self._context.delete_strategy_preset(selector)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        except RuntimeError:
            raise
        return dict(result)

    def _import_marketplace_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        service = self._ensure_marketplace()
        request = trading_pb2.ImportMarketplacePresetRequest()
        payload = params.get("payload", b"")
        if isinstance(payload, str):
            request.payload = base64.b64decode(payload.encode("ascii"))
        else:
            request.payload = payload or b""
        if params.get("filename"):
            request.filename = str(params["filename"])
        response = service.ImportPreset(request, None)
        return MessageToDict(response, preserving_proto_field_name=True)

    def _export_marketplace_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        service = self._ensure_marketplace()
        request = trading_pb2.ExportMarketplacePresetRequest()
        request.preset_id = str(params.get("preset_id") or "")
        if params.get("format"):
            request.format = str(params["format"])
        response = service.ExportPreset(request, None)
        payload = base64.b64encode(response.payload).decode("ascii")
        return {
            "preset": MessageToDict(response.preset, preserving_proto_field_name=True),
            "payload_base64": payload,
            "filename": response.filename,
        }

    def _remove_marketplace_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        service = self._ensure_marketplace()
        request = trading_pb2.RemoveMarketplacePresetRequest()
        request.preset_id = str(params.get("preset_id") or "")
        response = service.RemovePreset(request, None)
        return MessageToDict(response, preserving_proto_field_name=True)

    def _activate_marketplace_preset(self, params: Mapping[str, Any]) -> Mapping[str, Any]:
        service = self._ensure_marketplace()
        request = trading_pb2.ActivateMarketplacePresetRequest()
        request.preset_id = str(params.get("preset_id") or "")
        response = service.ActivatePreset(request, None)
        return MessageToDict(response, preserving_proto_field_name=True)


class LocalRuntimeServer:
    """Łączy serwisy gRPC i udostępnia je pod jednym adresem."""

    def __init__(
        self,
        context: LocalRuntimeContext,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_workers: int = 16,
        interceptors: Sequence[grpc.ServerInterceptor] | None = None,
        server_credentials: grpc.ServerCredentials | None = None,
    ) -> None:
        host = validate_plaintext_grpc_host(host)
        self._context = context
        self._startup: StartupGate | None = None
        server_interceptors = tuple(interceptors or ())
        self._server = grpc.server(
            ThreadPoolExecutor(max_workers=max_workers),
            interceptors=server_interceptors,
            options=(("grpc.so_reuseport", 0),) if server_credentials is not None else None,
        )
        trading_pb2_grpc.add_MarketDataServiceServicer_to_server(
            _MarketDataServicer(context), self._server
        )
        trading_pb2_grpc.add_OrderServiceServicer_to_server(_OrderServicer(context), self._server)
        if context.risk_store is not None:
            trading_pb2_grpc.add_RiskServiceServicer_to_server(_RiskServicer(context), self._server)
        trading_pb2_grpc.add_MetricsServiceServicer_to_server(
            _MetricsServicer(context), self._server
        )
        trading_pb2_grpc.add_RuntimeServiceServicer_to_server(
            _RuntimeServicer(context), self._server
        )
        trading_pb2_grpc.add_HealthServiceServicer_to_server(_HealthServicer(context), self._server)
        if context.marketplace_repository is not None and context.marketplace_enabled:
            trading_pb2_grpc.add_MarketplaceServiceServicer_to_server(
                _MarketplaceServicer(context),
                self._server,
            )
        address = f"{host}:{port}"
        if server_credentials is None:
            bound = self._server.add_insecure_port(address)
        else:
            bound = self._server.add_secure_port(address, server_credentials)
        if bound == 0:
            raise RuntimeError(f"Nie udało się zbindować adresu {address}")
        if port == 0:
            self._address = f"{host}:{bound}"
        else:
            self._address = address

    @property
    def address(self) -> str:
        return self._address

    @property
    def grpc_server(self) -> grpc.Server:
        return self._server

    def bind_start_cancellation(self, startup: StartupGate) -> None:
        self._startup = startup

    def start(self) -> None:
        if self._startup is None:
            self._server.start()
        else:
            self._startup.run(self._server.start)

    def stop(self, grace: float | None = 0.0) -> None:
        self._server.stop(grace).wait()

    def wait(self) -> None:
        self._server.wait_for_termination()


def build_local_runtime_context(
    *,
    config_path: str | Path = "config/runtime.yaml",
    entrypoint: str | None = None,
    secret_manager: SecretManager | None = None,
) -> LocalRuntimeContext:
    with ExitStack() as attempt:
        context = _build_local_runtime_context(
            config_path=config_path,
            entrypoint=entrypoint,
            secret_manager=secret_manager,
            attempt=attempt,
        )
        attempt.pop_all()
    return context


def _build_local_runtime_context(
    *,
    config_path: str | Path,
    entrypoint: str | None,
    secret_manager: SecretManager | None,
    attempt: ExitStack,
) -> LocalRuntimeContext:
    runtime_config = load_runtime_app_config(config_path)
    entrypoint_name = entrypoint or runtime_config.trading.default_entrypoint
    try:
        entrypoint_cfg = runtime_config.trading.entrypoints[entrypoint_name]
    except KeyError as exc:  # pragma: no cover - walidacja wejścia
        raise KeyError(f"Brak punktu wejścia '{entrypoint_name}' w runtime.yaml") from exc
    config_file = Path(config_path).expanduser().resolve()
    core_path = runtime_config.core.resolved_path or runtime_config.core.path
    core_config_path = (config_file.parent / core_path).resolve()
    core_config = load_core_config(core_config_path)
    environment_cfg = core_config.environments.get(entrypoint_cfg.environment)
    effective_strategy = entrypoint_cfg.strategy
    if effective_strategy and environment_cfg is not None:
        available = getattr(core_config, "strategies", {})
        if effective_strategy not in available:
            fallback_strategy = getattr(environment_cfg, "default_strategy", None)
            if fallback_strategy:
                effective_strategy = fallback_strategy
    effective_controller = entrypoint_cfg.controller
    if effective_controller and environment_cfg is not None:
        controllers = getattr(core_config, "runtime_controllers", {})
        if effective_controller not in controllers:
            fallback_controller = getattr(environment_cfg, "default_controller", None)
            if fallback_controller:
                effective_controller = fallback_controller
    sanitized_core_config = _sanitize_core_config(
        core_config,
        entrypoint_cfg.environment,
        strategy_override=effective_strategy,
        controller_override=effective_controller,
    )
    pipeline_module = sys.modules.get("bot_core.runtime.pipeline")
    if pipeline_module is not None and not hasattr(
        pipeline_module, "_ensure_local_market_data_availability"
    ):
        _LOGGER.warning(
            "Brak funkcji _ensure_local_market_data_availability – pomijam weryfikację danych OHLCV"
        )
        setattr(
            pipeline_module,
            "_ensure_local_market_data_availability",
            lambda *args, **kwargs: None,
        )
    if secret_manager is None:
        secret_manager = SecretManager(_InMemorySecretStorage())
    try:
        import bot_core.trading.engine as _trading_engine  # noqa: F401
    except SyntaxError as exc:  # pragma: no cover - degradacja do stubu
        _LOGGER.warning("Import trading.engine zakończył się błędem składni: %s", exc)
        stub = _build_trading_engine_stub()
        sys.modules["bot_core.trading.engine"] = stub
    except Exception as exc:  # pragma: no cover - inne błędy importu
        _LOGGER.warning("Import trading.engine zgłosił wyjątek: %s", exc)
    try:
        from bot_core.auto_trader import AutoTrader as _AutoTraderCls
    except Exception as exc:  # pragma: no cover - środowiska bez pełnego modułu trading
        _LOGGER.warning(
            "Nie udało się załadować AutoTradera – używam implementacji zastępczej: %s", exc
        )
        _AutoTraderCls = _AutoTraderStub
    environment_cfg = sanitized_core_config.environments.get(entrypoint_cfg.environment)
    if isinstance(secret_manager._storage, _InMemorySecretStorage) and environment_cfg is not None:
        keychain_key = getattr(environment_cfg, "keychain_key", None)
        credential_purpose = getattr(environment_cfg, "credential_purpose", "trading")
        env_value = getattr(environment_cfg, "environment", ExchangeEnvironment.PAPER)
        try:
            env_enum = (
                env_value
                if isinstance(env_value, ExchangeEnvironment)
                else ExchangeEnvironment(str(env_value))
            )
        except Exception:
            env_enum = ExchangeEnvironment.PAPER
        if keychain_key:
            stub_credentials = ExchangeCredentials(
                key_id="stub-key",
                secret="stub-secret",
                passphrase=None,
                environment=env_enum,
                permissions=("read", "trade"),
            )
            try:
                secret_manager.store_exchange_credentials(
                    keychain_key,
                    stub_credentials,
                    purpose=str(credential_purpose or "trading"),
                )
            except Exception:  # pragma: no cover - diagnostyka środowisk niestandardowych
                _LOGGER.debug("Nie udało się zapisać stubowych poświadczeń API", exc_info=True)

    pipeline = build_daily_trend_pipeline(
        environment_name=entrypoint_cfg.environment,
        strategy_name=effective_strategy,
        controller_name=effective_controller,
        config_path=core_config_path,
        secret_manager=secret_manager,
        risk_profile_name=entrypoint_cfg.risk_profile,
        core_config=sanitized_core_config,
        runtime_config=runtime_config,
    )
    close_bootstrap = getattr(pipeline.bootstrap, "close", None)
    if callable(close_bootstrap):
        attempt.callback(close_bootstrap)
    execution_service = getattr(pipeline, "execution_service", None)
    if (
        execution_service is not None
        and getattr(execution_service, "_price_resolver", None) is None
    ):
        execution_service._price_resolver = lambda symbol: 100.0  # type: ignore[attr-defined]
        markets = getattr(execution_service, "_markets", None)
        if isinstance(markets, dict):
            for symbol, market in list(markets.items()):
                markets[symbol] = MarketMetadata(
                    base_asset=market.base_asset,
                    quote_asset=market.quote_asset,
                    min_quantity=getattr(market, "min_quantity", 0.0),
                    min_notional=0.0,
                    step_size=getattr(market, "step_size", None),
                    tick_size=getattr(market, "tick_size", None),
                )
    controller_context = getattr(pipeline.controller, "execution_context", None)
    if (
        controller_context is not None
        and getattr(controller_context, "price_resolver", None) is None
    ):
        controller_context.price_resolver = lambda symbol: 100.0
    alert_router = getattr(pipeline.bootstrap, "alert_router", None)
    if alert_router is None:
        try:
            from bot_core.alerts.audit import InMemoryAlertAuditLog

            alert_router = DefaultAlertRouter(InMemoryAlertAuditLog())
        except Exception:  # pragma: no cover - fallback gdy brak modułu audytu
            alert_router = None
    active_alert_router = alert_router or DefaultAlertRouterStub()
    trading_controller = create_trading_controller(pipeline, active_alert_router)
    runner = DailyTrendRealtimeRunner(
        controller=pipeline.controller,
        trading_controller=trading_controller,
    )
    symbols = getattr(pipeline.controller, "symbols", ())
    if not symbols:
        raise RuntimeError("Zbudowany pipeline nie udostępnia żadnych symboli handlowych")
    gui_stub = _GuiStub(
        timeframe=getattr(pipeline.controller, "interval", "1h"),
        ai_manager=getattr(pipeline.bootstrap, "ai_manager", None),
        portfolio_manager=getattr(pipeline.bootstrap, "portfolio_governor", None),
    )
    market_data_provider = _AutoTraderMarketDataProvider(pipeline.data_source)
    auto_trader = _AutoTraderCls(
        _Emitter(),
        gui_stub,
        lambda: str(symbols[0]),
        market_data_provider=market_data_provider,
        risk_service=getattr(pipeline.bootstrap, "risk_engine", None),
        execution_service=pipeline.execution_service,
        bootstrap_context=pipeline.bootstrap,
        core_risk_engine=getattr(pipeline.bootstrap, "risk_engine", None),
        core_execution_service=pipeline.execution_service,
        ai_connector=getattr(pipeline.bootstrap, "ai_manager", None),
        decision_journal=getattr(pipeline.bootstrap, "decision_journal", None),
        decision_journal_context={"environment": pipeline.bootstrap.environment.name},
        controller_runner=runner,
        trusted_auto_confirm=True,
        mode_settings=getattr(runtime_config, "auto_trader", None),
    )
    adaptive_learner: AdaptiveStrategyLearner | None = None
    orchestrator_instance = getattr(pipeline.bootstrap, "decision_orchestrator", None)
    model_registry_path = getattr(runtime_config.ai, "model_registry_path", None)
    if orchestrator_instance is not None and model_registry_path:
        try:
            repository = FilesystemModelRepository(Path(model_registry_path))
            adaptive_learner = AdaptiveStrategyLearner(
                repository=repository,
                orchestrator=orchestrator_instance,
            )
        except Exception:  # pragma: no cover - diagnostyka inicjalizacji
            adaptive_learner = None
            _LOGGER.debug("Nie udało się zainicjalizować AdaptiveStrategyLearnera", exc_info=True)
        else:
            try:
                catalog = getattr(pipeline.controller, "strategy_catalog", None)
                available = None
                available_strategies = getattr(catalog, "available", None)
                if callable(available_strategies):
                    available = available_strategies()
                elif hasattr(DEFAULT_STRATEGY_CATALOG, "describe_engines"):
                    available = [
                        str(entry["engine"])
                        for entry in DEFAULT_STRATEGY_CATALOG.describe_engines(
                            capability_guard=pipeline.bootstrap.capability_guard
                        )
                    ]
                if available:
                    adaptive_learner.register_strategies("trend", available)
                attach_learner = getattr(catalog, "attach_adaptive_learner", None)
                if callable(attach_learner):
                    attach_learner(adaptive_learner)
                journal = getattr(pipeline.bootstrap, "decision_journal", None)
                if journal is not None:
                    pipeline.bootstrap.decision_journal = AdaptiveDecisionJournal(
                        journal=journal,
                        learner=adaptive_learner,
                    )
            except Exception:  # pragma: no cover - defensywne logowanie
                _LOGGER.debug(
                    "Nie udało się zarejestrować strategii w AdaptiveStrategyLearner", exc_info=True
                )
    retrain_scheduler: LocalRetrainScheduler | None = None
    retrain_cfg = getattr(runtime_config.ai, "retrain", None)
    if retrain_cfg and getattr(retrain_cfg, "enabled", False):
        schedule_expr = (
            getattr(retrain_cfg, "schedule", None)
            or runtime_config.ai.retrain_schedule
            or "0 3 * * *"
        )
        manifest_value = getattr(retrain_cfg, "manifest_path", None) or getattr(
            retrain_cfg, "manifest", None
        )
        if manifest_value:
            manifest_path = Path(manifest_value)
        else:
            manifest_path = None
        if manifest_path is not None and not manifest_path.is_absolute():
            manifest_path = (config_file.parent / manifest_path).resolve()
        output_value = getattr(retrain_cfg, "output_dir", None)
        if output_value:
            output_dir = Path(output_value)
        else:
            output_dir = (config_file.parent / "var/runtime/retraining").resolve()
        if manifest_path is not None and manifest_path.exists():
            output_dir = output_dir.expanduser().resolve()
            try:
                scheduler_candidate = LocalRetrainScheduler.build(
                    cron_expression=schedule_expr,
                    manifest_path=manifest_path,
                    output_dir=output_dir,
                    ai_manager=getattr(pipeline.bootstrap, "ai_manager", None),
                    journal=getattr(pipeline.bootstrap, "decision_journal", None),
                    capability_guard=pipeline.bootstrap.capability_guard,
                )
            except Exception:  # pragma: no cover - diagnostyka
                _LOGGER.debug("Nie udało się zbudować harmonogramu retrainingu", exc_info=True)
            else:
                retrain_scheduler = scheduler_candidate
                if retrain_scheduler is not None:
                    previous_handler = runner.on_cycle_complete

                    def _invoke_scheduler(results: Sequence[Any]) -> None:
                        try:
                            retrain_scheduler.maybe_run()
                        except Exception:  # pragma: no cover - defensywne logowanie
                            _LOGGER.debug("Błąd podczas uruchamiania retrainingu", exc_info=True)
                        if callable(previous_handler):
                            previous_handler(results)

                    runner.on_cycle_complete = _invoke_scheduler
    risk_store: RiskSnapshotStore | None = None
    risk_builder: RiskSnapshotBuilder | None = None
    risk_publisher: RiskSnapshotPublisher | None = None
    risk_engine = getattr(pipeline.bootstrap, "risk_engine", None)
    if risk_engine is not None:
        try:
            snapshot_store = RiskSnapshotStore(maxlen=512)
            risk_store = snapshot_store
            risk_builder = RiskSnapshotBuilder(risk_engine)

            def _append_snapshot(snapshot: RiskSnapshot) -> None:
                try:
                    proto = snapshot.to_proto()
                except Exception:  # pragma: no cover - diagnostyka konwersji
                    _LOGGER.debug(
                        "Nie udało się przekształcić RiskSnapshot w protobuf", exc_info=True
                    )
                    return
                snapshot_store.append(proto)

            risk_publisher = RiskSnapshotPublisher(
                risk_builder,
                profiles=(pipeline.risk_profile_name,),
                sinks=[_append_snapshot],
            )
        except Exception:  # pragma: no cover - diagnostyka
            _LOGGER.exception("Nie udało się zainicjalizować komponentów RiskService")
            risk_store = risk_builder = risk_publisher = None
    metrics_registry = get_global_metrics_registry()
    observability_cfg = getattr(runtime_config, "observability", None)
    prometheus_exporter: LocalPrometheusExporter | None = None
    if observability_cfg is not None:
        metrics_cfg = getattr(observability_cfg, "prometheus", None)
        if metrics_cfg is not None and getattr(metrics_cfg, "enabled", True):
            prometheus_exporter = LocalPrometheusExporter(
                host=getattr(metrics_cfg, "host", "127.0.0.1"),
                port=int(getattr(metrics_cfg, "port", 0) or 0),
                metrics_path=getattr(metrics_cfg, "path", "/metrics"),
                registry=metrics_registry,
                capability_guard=pipeline.bootstrap.capability_guard,
            )
        alerts_cfg = getattr(observability_cfg, "alerts", None)
        if alerts_cfg is not None:
            severity_value = getattr(alerts_cfg, "min_severity", "warning") or "warning"
            try:
                severity_enum = AlertSeverity(str(severity_value).lower())
            except Exception:
                severity_enum = AlertSeverity.WARNING
            try:
                # The dispatcher owns this singleton across local contexts.
                ensure_offline_logging_sink(min_severity=severity_enum)
            except Exception:  # pragma: no cover - rejestracja alertów nie powinna blokować
                _LOGGER.debug("Nie udało się zarejestrować sinka alertów offline", exc_info=True)
    marketplace_cfg = getattr(runtime_config, "marketplace", None)
    marketplace_repository: PresetRepository | None = None
    marketplace_signing_keys: dict[str, bytes] = {}
    marketplace_trust_policy: MarketplaceTrustPolicy | None = None
    marketplace_environment = "development"
    marketplace_allow_unsigned = False
    marketplace_enabled = True
    if marketplace_cfg is not None:
        marketplace_enabled = bool(getattr(marketplace_cfg, "enabled", True))
        marketplace_environment = (
            str(getattr(marketplace_cfg, "trust_environment", "development")).strip().lower()
        )
        # This is a startup/security configuration operation.  Do not place it
        # inside artifact-level exception handling: production must fail hard.
        marketplace_trust_policy = marketplace_cfg.build_trust_policy()
        presets_location = getattr(marketplace_cfg, "presets_path", "config/marketplace/presets")
        presets_path = Path(presets_location)
        if not presets_path.is_absolute():
            presets_path = (config_file.parent / presets_path).resolve()
        marketplace_repository = PresetRepository(presets_path)
        marketplace_repository.root.mkdir(parents=True, exist_ok=True)
        raw_keys = getattr(marketplace_cfg, "signing_keys", {}) or {}
        if isinstance(raw_keys, Mapping):
            for key_id, raw_value in raw_keys.items():
                try:
                    marketplace_signing_keys[str(key_id)] = decode_key_material(raw_value)
                except Exception:  # pragma: no cover - defensywne logowanie
                    _LOGGER.debug(
                        "Nie udało się zdekodować klucza podpisu Marketplace %s",
                        key_id,
                        exc_info=True,
                    )
        marketplace_allow_unsigned = bool(getattr(marketplace_cfg, "allow_unsigned", False))
    presets_root_env = os.environ.get("BOTCORE_STRATEGY_PRESETS_DIR")
    if presets_root_env:
        strategy_presets_dir = Path(presets_root_env).expanduser().resolve()
    else:
        strategy_presets_dir = (config_file.parent / "runtime_presets").resolve()

    context = LocalRuntimeContext(
        config=runtime_config,
        entrypoint=entrypoint_cfg,
        config_path=config_file,
        pipeline=pipeline,
        trading_controller=trading_controller,
        runner=runner,
        auto_trader=auto_trader,
        alert_router=active_alert_router,
        secret_manager=secret_manager,
        risk_store=risk_store,
        risk_builder=risk_builder,
        risk_publisher=risk_publisher,
        metrics_registry=metrics_registry,
        auth_token=getattr(runtime_config.execution, "auth_token", None),
        prometheus_exporter=prometheus_exporter,
        marketplace_repository=marketplace_repository,
        marketplace_signing_keys=marketplace_signing_keys,
        marketplace_trust_policy=marketplace_trust_policy,
        marketplace_environment=marketplace_environment,
        marketplace_allow_unsigned=marketplace_allow_unsigned,
        marketplace_enabled=marketplace_enabled,
        strategy_presets_dir=strategy_presets_dir,
        adaptive_learner=adaptive_learner,
        retrain_scheduler=retrain_scheduler,
    )
    if marketplace_repository is not None and marketplace_enabled:
        context.reload_marketplace_presets()
    return context


__all__ = [
    "LocalRuntimeContext",
    "LocalRuntimeServer",
    "build_local_runtime_context",
]
