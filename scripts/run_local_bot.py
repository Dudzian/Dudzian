""" ""Uruchamia lokalny backend bota (AutoTrader + serwer gRPC) na potrzeby UI.

Uzupełnienie: nowy klient PySide6 można wystartować poleceniem
`python -m ui.pyside_app --config ui/config/example.yaml [--enable-cloud-runtime]`
po otrzymaniu komunikatu `ready` z tego skryptu.
"""

from __future__ import annotations

import argparse

import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Mapping, Optional, Sequence, cast

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bot_core.api.server import build_local_runtime_context, LocalRuntimeServer
from bot_core.execution.live_router import LiveExecutionRouter
from bot_core.exchanges.base import Environment as ExchangeEnvironment
from bot_core.logging.config import install_metrics_logging_handler
from bot_core.runtime.state_manager import RuntimeStateError, RuntimeStateManager
from bot_core.runtime._grpc_support import validate_plaintext_grpc_host
from bot_core.runtime.cloud_client import (
    CloudClientOptions,
    CloudHandshakeResult,
    LicenseIdentity,
    load_cloud_client_options,
    load_license_identity,
    perform_cloud_handshake,
)

try:  # pragma: no cover - opcjonalny manifest cloudowy
    from bot_core.runtime.cloud_profiles import resolve_runtime_cloud_client
except Exception:  # pragma: no cover - fallback gdy moduł nie jest dostępny
    resolve_runtime_cloud_client = None  # type: ignore[assignment]
from bot_core.auto_trader.ai_governor import AutoTraderAIGovernorRunner
from bot_core.auto_trader.demo import build_demo_ai_governor_snapshot
from bot_core.security.base import SecretStorageError
from bot_core.observability.metrics import CounterMetric, summarize_live_execution_metrics
from core.reporting import DemoPaperReport, GuardrailReport
from scripts._cli_stdio import configure_cli_stdio

_LOGGER = logging.getLogger(__name__)


class _CloudFallbackSentinel:
    pass


CLOUD_FALLBACK: Final[_CloudFallbackSentinel] = _CloudFallbackSentinel()


def _get_nested_mapping_value(payload: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = payload
    for segment in dotted_path.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return None
        current = current[segment]
    return current


def _build_preview_plan(args: argparse.Namespace, config_path: Path) -> tuple[int, dict[str, Any]]:
    if args.mode == "live":
        return 2, {
            "status": "blocked",
            "reason": "preview_plan_forbids_live_mode",
            "mode": args.mode,
            "config_path": str(config_path),
            "exchange_io": "disabled",
            "order_execution": "disabled",
            "api_keys_required": False,
        }

    loaded: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        return 2, {
            "status": "blocked",
            "reason": "config_not_mapping",
            "mode": args.mode,
            "config_path": str(config_path),
            "exchange_io": "disabled",
            "order_execution": "disabled",
            "api_keys_required": False,
        }

    checks = {
        "trading.enable_paper_mode": _get_nested_mapping_value(loaded, "trading.enable_paper_mode"),
        "trading.enable_live_mode": _get_nested_mapping_value(loaded, "trading.enable_live_mode"),
        "execution.default_mode": _get_nested_mapping_value(loaded, "execution.default_mode"),
        "execution.force_paper_when_offline": _get_nested_mapping_value(
            loaded, "execution.force_paper_when_offline"
        ),
        "execution.live.enabled": _get_nested_mapping_value(loaded, "execution.live.enabled"),
    }
    issues: list[str] = []
    if checks["trading.enable_paper_mode"] is not True:
        issues.append("unsafe_config:trading.enable_paper_mode")
    if checks["trading.enable_live_mode"] is not False:
        issues.append("unsafe_config:trading.enable_live_mode")
    if checks["execution.default_mode"] != "paper":
        issues.append("unsafe_config:execution.default_mode")
    if checks["execution.force_paper_when_offline"] is not True:
        issues.append("unsafe_config:execution.force_paper_when_offline")
    if checks["execution.live.enabled"] is not False:
        issues.append("unsafe_config:execution.live.enabled")

    return (0 if not issues else 2), {
        "status": "ok" if not issues else "blocked",
        "mode": args.mode,
        "config_path": str(config_path),
        "entrypoint": args.entrypoint,
        "exchange_io": "disabled",
        "order_execution": "disabled",
        "api_keys_required": False,
        "runtime_started": False,
        "checks": checks,
        "issues": issues,
        "note": "preview_plan_only_no_runtime_no_exchange_no_orders",
    }


def _configure_logging(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    )


def _build_demo_ai_snapshot() -> Mapping[str, Any] | None:
    try:
        snapshot: Mapping[str, object] = build_demo_ai_governor_snapshot()
        return snapshot
    except Exception:  # pragma: no cover - diagnostyka pomocnicza
        _LOGGER.debug("Nie udało się zbudować snapshotu demo AI Governora", exc_info=True)
        return None


def _build_runtime_ai_governor_snapshot(
    context: Any, history_limit: int = 12
) -> Mapping[str, Any] | None:
    """Wykorzystuje rzeczywisty orchestrator do zbudowania snapshotu AI Governora."""

    pipeline = getattr(context, "pipeline", None)
    bootstrap = getattr(pipeline, "bootstrap", None)
    orchestrator = getattr(bootstrap, "decision_orchestrator", None)
    if orchestrator is None:
        return None

    try:
        runner = AutoTraderAIGovernorRunner(orchestrator)
        limit = max(1, history_limit // 3)
        for mode in ("scalping", "hedge", "grid"):
            runner.run_until(mode=mode, limit=limit)
        snapshot: Mapping[str, object] = runner.snapshot()
        return snapshot
    except Exception:  # pragma: no cover - diagnostyka runtime
        _LOGGER.debug(
            "Nie udało się zbudować snapshotu AI Governora z kontekstu runtime", exc_info=True
        )
        return None


def _write_ready_payload(
    address: str,
    *,
    ready_file: Optional[str],
    emit_stdout: bool,
    metrics_url: str | None = None,
    cloud_payload: Mapping[str, Any] | None = None,
    ai_governor_snapshot: Mapping[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"event": "ready", "address": address, "pid": os.getpid()}
    if metrics_url:
        payload["metrics_url"] = metrics_url
    if cloud_payload is not None:
        payload["cloud"] = cloud_payload
    if ai_governor_snapshot is not None:
        payload["ai_governor"] = ai_governor_snapshot
    serialized = json.dumps(payload, ensure_ascii=False)
    if ready_file:
        Path(ready_file).expanduser().write_text(serialized, encoding="utf-8")
    if emit_stdout:
        print(serialized, flush=True)


def _determine_entrypoint_name(config: Any, entrypoint_obj: Any, fallback: str | None) -> str:
    if fallback:
        return fallback
    entrypoints = getattr(getattr(config, "trading", None), "entrypoints", {}) or {}
    for name, candidate in entrypoints.items():
        if candidate is entrypoint_obj:
            return str(name)
    return fallback or "unknown"


def _normalize_environment(value: Any) -> ExchangeEnvironment:
    if isinstance(value, ExchangeEnvironment):
        return value
    try:
        return ExchangeEnvironment(str(value).lower())
    except Exception:
        return ExchangeEnvironment.PAPER


def _validate_runtime_context(context: Any, mode: str) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {"mode": mode}

    entrypoint_cfg = getattr(context, "entrypoint", None)
    details["environment"] = getattr(entrypoint_cfg, "environment", None)
    details["strategy"] = getattr(entrypoint_cfg, "strategy", None)
    details["risk_profile"] = getattr(entrypoint_cfg, "risk_profile", None)

    pipeline = getattr(context, "pipeline", None)
    bootstrap = getattr(pipeline, "bootstrap", None)
    runtime_environment = getattr(bootstrap, "environment", None)
    keychain_key = getattr(runtime_environment, "keychain_key", None)
    credential_purpose = getattr(runtime_environment, "credential_purpose", "trading")
    expected_env = _normalize_environment(
        getattr(runtime_environment, "environment", ExchangeEnvironment.PAPER)
    )
    details["keychain_key"] = keychain_key
    details["expected_environment"] = expected_env.value

    if keychain_key:
        try:
            context.secret_manager.load_exchange_credentials(
                keychain_key,
                expected_environment=expected_env,
                purpose=str(credential_purpose or "trading"),
                required_permissions=getattr(runtime_environment, "required_permissions", None),
                forbidden_permissions=getattr(runtime_environment, "forbidden_permissions", None),
            )
            details["credentials_validated"] = True
        except SecretStorageError as exc:
            errors.append(f"Walidacja poświadczeń '{keychain_key}' nie powiodła się: {exc}")
        except Exception as exc:  # pragma: no cover - defensywne
            errors.append(f"Nie udało się zweryfikować poświadczeń '{keychain_key}': {exc}")
    else:
        warnings.append("Środowisko nie określa klucza API – pomijam walidację poświadczeń.")

    controller = getattr(pipeline, "controller", None)
    symbols = tuple(getattr(controller, "symbols", ()) or ())
    details["symbols"] = list(symbols)
    if not symbols:
        errors.append("Kontroler strategii nie udostępnia żadnych symboli handlowych.")

    return {"errors": errors, "warnings": warnings, "details": details}


def _collect_paper_exchange_metrics(context: Any) -> dict[str, Any]:
    config = getattr(context, "config", None)
    trading_cfg = getattr(config, "trading", None)
    entrypoints = getattr(trading_cfg, "entrypoints", {}) if trading_cfg is not None else {}
    if not isinstance(entrypoints, Mapping):
        return {}

    metrics_registry = getattr(context, "metrics_registry", None)
    rate_metric = None
    error_metric = None
    health_metric = None
    if metrics_registry is not None:
        try:
            rate_metric = metrics_registry.get("bot_exchange_rate_limited_total")
        except KeyError:  # pragma: no cover - rejestr bez metryki rate-limitów
            rate_metric = None
        try:
            error_metric = metrics_registry.get("bot_exchange_errors_total")
        except KeyError:  # pragma: no cover - rejestr bez metryki błędów sieciowych
            error_metric = None
        try:
            health_metric = metrics_registry.get("bot_exchange_health_status")
        except KeyError:  # pragma: no cover - opcjonalna metryka zdrowia
            health_metric = None

    summary: dict[str, Any] = {}
    severities = ("warning", "error", "critical")
    for name, entrypoint in entrypoints.items():
        environment = str(getattr(entrypoint, "environment", "") or "")
        if "paper" not in environment.lower():
            continue
        exchange = environment.split("_")[0].lower() if environment else str(name).lower()
        rate_value = 0.0
        if rate_metric is not None:
            try:
                rate_value = float(rate_metric.value(labels={"exchange": exchange}))
            except Exception:  # pragma: no cover - defensywne
                rate_value = 0.0
        error_value = 0.0
        if error_metric is not None:
            for severity in severities:
                try:
                    error_value += float(
                        error_metric.value(labels={"exchange": exchange, "severity": severity})
                    )
                except Exception:  # pragma: no cover - defensywne
                    continue
        health_value: float | None = None
        if health_metric is not None:
            try:
                health_value = float(health_metric.value(labels={"exchange": exchange}))
            except Exception:  # pragma: no cover - defensywne
                health_value = None

        summary[str(name)] = {
            "environment": environment,
            "exchange": exchange,
            "rate_limited_events": rate_value,
            "network_errors": error_value,
            "health_status": health_value,
        }

    return summary


def _collect_live_execution_metrics(context: Any) -> dict[str, Any]:
    pipeline = getattr(context, "pipeline", None)
    registry = getattr(context, "metrics_registry", None)
    if pipeline is None or registry is None:
        return {}

    execution_service = getattr(pipeline, "execution_service", None)
    if not isinstance(execution_service, LiveExecutionRouter):
        return {}

    controller = getattr(pipeline, "controller", None)
    execution_context = getattr(controller, "execution_context", None)
    portfolio_id = getattr(execution_context, "portfolio_id", None)
    symbols: Sequence[str] = tuple(getattr(controller, "symbols", ()) or ())

    try:
        exchanges: Sequence[str] = execution_service.list_adapters()
    except Exception:  # pragma: no cover - defensywne
        exchanges = ()

    symbols_candidates: Sequence[str | None] = symbols or (None,)
    exchange_candidates: Sequence[str | None] = exchanges or (None,)

    route_values: set[str] = set()
    try:
        routed_metric = registry.get("live_orders_total")
    except KeyError:
        routed_metric = None
    if isinstance(routed_metric, CounterMetric):
        for labels, _ in routed_metric.samples():
            route_label = dict(labels).get("route")
            if route_label:
                route_values.add(str(route_label))

    route_candidates: tuple[str | None, ...]
    if route_values:
        route_candidates = tuple(sorted(route_values)) + (None,)
    else:
        route_candidates = (None,)

    entries: list[dict[str, Any]] = []
    for symbol in symbols_candidates:
        for exchange in exchange_candidates:
            for route in route_candidates:
                summary = summarize_live_execution_metrics(
                    registry,
                    exchange=exchange,
                    symbol=symbol,
                    portfolio=portfolio_id,
                    route=route,
                )
                entries.append(
                    {
                        "exchange": exchange,
                        "symbol": symbol,
                        "portfolio": portfolio_id,
                        "route": route,
                        "metrics": summary,
                    }
                )

    return {
        "portfolio": portfolio_id,
        "symbols": list(symbols),
        "entries": entries,
    }


def _write_report(report_dir: str | Path, payload: Mapping[str, Any]) -> Path:
    report_path = Path(report_dir).expanduser().resolve()
    report_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    filename = f"run_local_bot_{payload.get('mode', 'unknown')}_{timestamp}.json"
    destination = report_path / filename
    sanitized = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    resolved_destination = destination.resolve()
    sanitized["report_json"] = str(resolved_destination)
    destination.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved_destination


def _wait_for_shutdown(stop_event: threading.Event, deadline: float | None) -> None:
    try:
        while not stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                stop_event.set()
                break
            time.sleep(0.5)
    except KeyboardInterrupt:  # pragma: no cover - alternatywna obsługa sygnałów
        stop_event.set()


def _serialize_cloud_payload(
    options: CloudClientOptions,
    identity: LicenseIdentity | None,
    handshake: CloudHandshakeResult | None,
) -> dict[str, Any]:
    client_cfg = options.client
    payload: dict[str, Any] = {
        "mode": "cloud",
        "target": client_cfg.address,
        "configPath": str(options.config_path),
        "entrypoint": client_cfg.fallback_entrypoint,
        "allowLocalFallback": bool(client_cfg.allow_local_fallback),
        "autoConnect": bool(client_cfg.auto_connect),
        "useTls": bool(options.tls_credentials is not None),
        "metadataKeys": sorted((client_cfg.metadata or {}).keys()),
        "metadataEnv": sorted((client_cfg.metadata_env or {}).values()),
        "metadataFiles": sorted((client_cfg.metadata_files or {}).values()),
    }
    if identity is not None:
        payload["identity"] = {
            "licenseId": identity.license_id,
            "fingerprint": identity.fingerprint,
            "source": identity.source,
        }
    if handshake is not None:
        payload["handshake"] = {
            "status": handshake.status,
            "message": handshake.message,
            "licenseId": handshake.license_id,
            "fingerprint": handshake.fingerprint,
            "expiresAt": handshake.expires_at.isoformat() if handshake.expires_at else None,
        }
    return payload


def _run_cloud_proxy(
    args: argparse.Namespace,
    report_payload: dict[str, Any],
    options: CloudClientOptions,
    identity: LicenseIdentity | None,
    handshake: CloudHandshakeResult | None,
    *,
    ai_governor_snapshot: Mapping[str, Any] | None,
    original_mode: str,
) -> int | _CloudFallbackSentinel:
    cloud_payload = _serialize_cloud_payload(options, identity, handshake)
    report_payload["cloud"] = cloud_payload
    if cloud_payload.get("entrypoint"):
        report_payload["entrypoint"] = cloud_payload["entrypoint"]

    handshake_status = getattr(handshake, "status", None)
    report_payload["cloud_status"] = handshake_status or "missing_handshake"
    allowed_statuses = {"ok", "not_required"}

    if handshake is None or handshake_status not in allowed_statuses:
        message = (
            "Brak wyniku handshake cloudowego (brak licencji lub fingerprintu)"
            if handshake is None
            else f"Handshake cloudowy niepoprawny: {handshake_status} ({handshake.message or 'brak komunikatu'})"
        )
        report_payload["mode"] = original_mode
        if options.client.allow_local_fallback:
            report_payload.setdefault("warnings", []).append(message)
            report_payload["cloud_fallback"] = True
            return CLOUD_FALLBACK
        report_payload.setdefault("errors", []).append(message)
        report_payload.setdefault("status", "cloud_error")
        return 4

    report_payload["mode"] = "cloud"
    emit_stdout = not args.no_ready_stdout
    _write_ready_payload(
        options.client.address,
        ready_file=args.ready_file,
        emit_stdout=emit_stdout,
        metrics_url=None,
        cloud_payload=cloud_payload,
        ai_governor_snapshot=ai_governor_snapshot,
    )
    stop_event = threading.Event()
    deadline = time.monotonic() + args.max_runtime if args.max_runtime > 0 else None

    def _handle_signal(_signum, _frame) -> None:  # pragma: no cover - obsługa sygnałów
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_signal)

    _wait_for_shutdown(stop_event, deadline)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    configure_cli_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="config/runtime.yaml", help="Ścieżka do pliku runtime.yaml"
    )
    parser.add_argument("--entrypoint", help="Nazwa punktu wejścia z sekcji trading.entrypoints")
    parser.add_argument("--host", default="127.0.0.1", help="Adres nasłuchiwania serwera gRPC")
    parser.add_argument("--port", default=0, type=int, help="Port serwera gRPC (0 = automatyczny)")
    parser.add_argument("--log-level", default="INFO", help="Poziom logowania")
    parser.add_argument(
        "--ready-file", help="Opcjonalny plik, do którego zostanie zapisany adres serwera"
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "paper", "live"),
        default="paper",
        help="Tryb uruchomienia runtime (demo -> paper -> live).",
    )
    parser.add_argument(
        "--state-dir",
        default="var/runtime",
        help="Katalog przechowujący checkpointy scenariuszy E2E.",
    )
    parser.add_argument(
        "--report-dir",
        default="logs/e2e",
        help="Katalog, w którym zostanie zapisany raport końcowy scenariusza.",
    )
    parser.add_argument(
        "--report-markdown-dir",
        default="reports/e2e",
        help="Katalog docelowy raportu Markdown generowanego na koniec scenariusza.",
    )
    parser.add_argument(
        "--no-ready-stdout",
        action="store_true",
        help="Nie wypisuj komunikatu gotowości na stdout (użyteczne przy uruchomieniach z QProcess)",
    )
    parser.add_argument(
        "--manual-confirm",
        action="store_true",
        help="Nie aktywuj automatycznie auto-tradingu (wymaga ręcznego potwierdzenia w UI)",
    )
    parser.add_argument(
        "--max-runtime",
        type=float,
        default=0.0,
        help="Maksymalny czas działania runtime w sekundach (0 = bez limitu).",
    )
    parser.add_argument(
        "--enable-cloud-runtime",
        action="store_true",
        help="Wymusza wykorzystanie profilu cloudowego z config/runtime.yaml",
    )
    parser.add_argument(
        "--cloud-client-config",
        default="config/cloud/client.yaml",
        help="Ścieżka do config/cloud/client.yaml dla trybu cloud",
    )
    parser.add_argument(
        "--preview-plan",
        action="store_true",
        help=(
            "Tryb planu bezpieczeństwa: nie uruchamia runtime, nie łączy z exchange "
            "i nie wykonuje zleceń."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.log_level)
    try:
        args.host = validate_plaintext_grpc_host(args.host)
    except ValueError as exc:
        _LOGGER.error("Niepoprawny adres lokalnego gRPC: %s", exc)
        return 2

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        _LOGGER.error("Nie odnaleziono pliku konfiguracji runtime: %s", config_path)
        return 2

    if args.preview_plan:
        preview_exit_code, payload = _build_preview_plan(args, config_path)
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return preview_exit_code

    state_manager = RuntimeStateManager(args.state_dir)
    report_root = Path(args.report_dir).expanduser().resolve()
    report_markdown_dir = Path(args.report_markdown_dir).expanduser().resolve()
    report_payload: dict[str, Any] = {
        "mode": args.mode,
        "config_path": str(config_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "errors": [],
        "warnings": [],
    }
    ai_governor_snapshot: Mapping[str, Any] | None = _build_demo_ai_snapshot()
    if ai_governor_snapshot is not None:
        report_payload["ai_governor"] = ai_governor_snapshot

    cloud_options: CloudClientOptions | None = None
    cloud_identity: LicenseIdentity | None = None
    cloud_handshake: CloudHandshakeResult | None = None
    if args.enable_cloud_runtime:
        try:
            cloud_options = load_cloud_client_options(args.cloud_client_config)
        except Exception as exc:
            _LOGGER.error("Nie udało się wczytać config/cloud/client.yaml: %s", exc)
            return 2
        cloud_identity = load_license_identity()
        if cloud_identity is None:
            _LOGGER.warning(
                "Tryb cloud aktywny, ale brak aktywnej licencji lub fingerprintu (var/security/license_status.json)"
            )
        try:
            cloud_handshake = (
                perform_cloud_handshake(cloud_options, cloud_identity)
                if cloud_identity is not None
                else None
            )
        except Exception as exc:
            _LOGGER.warning("Handshake cloudowy nie powiódł się: %s", exc)
            cloud_handshake = CloudHandshakeResult(status="error", message=str(exc))

    context = None
    server: LocalRuntimeServer | None = None
    exit_code: int = 0
    runtime_started = False
    checkpoint = None
    decision_events: tuple[Mapping[str, Any], ...] = ()
    paper_metrics_summary: dict[str, Any] | None = None
    live_metrics_summary: dict[str, Any] | None = None

    try:
        if cloud_options is not None:
            proxy_result = _run_cloud_proxy(
                args,
                report_payload,
                cloud_options,
                cloud_identity,
                cloud_handshake,
                ai_governor_snapshot=ai_governor_snapshot,
                original_mode=args.mode,
            )
            if proxy_result is CLOUD_FALLBACK:
                cloud_options = None
            else:
                assert isinstance(proxy_result, int)
                exit_code = cast(int, proxy_result)

        if cloud_options is None:
            context = build_local_runtime_context(
                config_path=str(config_path),
                entrypoint=args.entrypoint,
            )

            entrypoint_name = _determine_entrypoint_name(
                context.config, context.entrypoint, args.entrypoint
            )
            report_payload["entrypoint"] = entrypoint_name

            validation = _validate_runtime_context(context, args.mode)
            report_payload["validation"] = validation["details"]
            report_payload["warnings"].extend(validation["warnings"])
            if validation["errors"]:
                report_payload["errors"].extend(validation["errors"])
                report_payload["status"] = "validation_failed"
                exit_code = 3

            if exit_code == 0 and args.mode in {"paper", "live"}:
                try:
                    checkpoint = state_manager.require_checkpoint(
                        target_mode=args.mode,
                        entrypoint=entrypoint_name,
                    )
                    report_payload["checkpoint"] = checkpoint.to_dict()
                except RuntimeStateError as exc:
                    message = str(exc)
                    report_payload["errors"].append(message)
                    report_payload["status"] = "blocked"
                    exit_code = 3

            if exit_code == 0 and args.mode == "live":
                try:
                    execution_settings = getattr(context.config, "execution", None)
                    if execution_settings is not None:
                        setattr(execution_settings, "default_mode", "live")
                except Exception:  # pragma: no cover - defensywne
                    _LOGGER.debug(
                        "Nie udało się wymusić trybu live w konfiguracji runtime", exc_info=True
                    )

            if exit_code == 0:
                runtime_snapshot = _build_runtime_ai_governor_snapshot(context, history_limit=12)
                if runtime_snapshot is not None:
                    ai_governor_snapshot = runtime_snapshot
                    report_payload["ai_governor"] = ai_governor_snapshot
                elif ai_governor_snapshot is None:
                    ai_governor_snapshot = _build_demo_ai_snapshot()
                    if ai_governor_snapshot is not None:
                        report_payload["ai_governor"] = ai_governor_snapshot

                observability_cfg = getattr(context.config, "observability", None)
                enable_metrics_handler = True
                if observability_cfg is not None:
                    enable_metrics_handler = getattr(observability_cfg, "enable_log_metrics", True)
                if enable_metrics_handler:
                    install_metrics_logging_handler()

                context.start(auto_confirm=not args.manual_confirm)
                runtime_started = True
                server = LocalRuntimeServer(context, host=args.host, port=args.port)
                server.start()
                metrics_url = context.metrics_endpoint
                report_payload["metrics_endpoint"] = metrics_url
                _write_ready_payload(
                    server.address,
                    ready_file=args.ready_file,
                    emit_stdout=not args.no_ready_stdout,
                    metrics_url=metrics_url,
                    ai_governor_snapshot=ai_governor_snapshot,
                )

                stop_event = threading.Event()
                deadline = time.monotonic() + args.max_runtime if args.max_runtime > 0 else None

                def _handle_signal(signum, frame):  # noqa: D401, ANN001
                    del signum, frame
                    stop_event.set()

                for sig in (signal.SIGINT, signal.SIGTERM):
                    signal.signal(sig, _handle_signal)

                _wait_for_shutdown(stop_event, deadline)

    except Exception as exc:  # pragma: no cover - defensywne logowanie
        if exit_code == 0:
            exit_code = 2
        report_payload["errors"].append(str(exc))
        report_payload.setdefault("status", "error")
        _LOGGER.error("Błąd podczas uruchamiania lokalnego runtime: %s", exc)
    finally:
        if context is not None:
            try:
                pipeline = getattr(context, "pipeline", None)
                bootstrap = getattr(pipeline, "bootstrap", None)
                journal = getattr(bootstrap, "decision_journal", None)
                if journal is not None and hasattr(journal, "export"):
                    exported = tuple(journal.export())
                    decision_events = exported
                    report_payload["decision_events"] = len(exported)
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug("Nie udało się pobrać zdarzeń z decision journal", exc_info=True)

        if paper_metrics_summary is None and context is not None:
            try:
                paper_metrics_summary = _collect_paper_exchange_metrics(context)
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug(
                    "Nie udało się zebrać metryk papierowych scenariuszy giełdowych", exc_info=True
                )
                paper_metrics_summary = {}

        if live_metrics_summary is None and context is not None:
            try:
                live_metrics_summary = _collect_live_execution_metrics(context)
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug("Nie udało się zebrać metryk egzekucji live", exc_info=True)
                live_metrics_summary = {}

        if server is not None:
            try:
                server.stop(0.5)
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug("Błąd podczas zatrzymywania serwera gRPC", exc_info=True)
        if context is not None:
            try:
                close_context = getattr(context, "close", None)
                if callable(close_context):
                    close_context()
                elif runtime_started:
                    context.stop()
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug("Błąd podczas zatrzymywania kontekstu runtime", exc_info=True)

        if exit_code == 0 and args.mode == "demo":
            try:
                checkpoint = state_manager.record_checkpoint(
                    entrypoint=report_payload.get("entrypoint", args.entrypoint or ""),
                    mode="demo",
                    config_path=str(config_path),
                    metadata={
                        "metrics_endpoint": report_payload.get("metrics_endpoint"),
                    },
                )
            except Exception:  # pragma: no cover - defensywne
                _LOGGER.debug(
                    "Nie udało się zapisać checkpointu po scenariuszu demo", exc_info=True
                )
        if checkpoint is not None:
            report_payload["checkpoint"] = checkpoint.to_dict()

        report_payload.setdefault("status", "success" if exit_code == 0 else "error")
        report_payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        guardrail_payload: dict[str, Any] | None = None
        try:
            demo_report = DemoPaperReport.from_payload(
                report_payload, decision_events=decision_events
            )
            markdown_path = demo_report.write_markdown(report_markdown_dir)
            report_payload["report_markdown"] = str(markdown_path.resolve())
        except Exception:  # pragma: no cover - defensywne
            _LOGGER.debug("Nie udało się wygenerować raportu Markdown", exc_info=True)
        try:
            registry = getattr(context, "metrics_registry", None) if context is not None else None
            io_queue_cfg = (
                getattr(getattr(context, "config", None), "io_queue", None)
                if context is not None
                else None
            )
            log_directory = (
                getattr(io_queue_cfg, "log_directory", None) if io_queue_cfg is not None else None
            )
            if not log_directory:
                log_directory = "logs/guardrails"
            raw_validation = report_payload.get("validation")
            validation_details = raw_validation if isinstance(raw_validation, Mapping) else {}
            environment_hint = str(
                validation_details.get("expected_environment")
                or validation_details.get("environment")
                or ""
            )
            guardrail_report = GuardrailReport.from_sources(
                registry=registry,
                log_directory=log_directory,
                environment_hint=environment_hint or None,
            )
            guardrail_dir = report_root / "guardrails"
            guardrail_path = guardrail_report.write_markdown(guardrail_dir)
            guardrail_payload = {
                "report_markdown": str(guardrail_path.resolve()),
                "summary": guardrail_report.to_dict(),
                "log_directory": str(Path(log_directory).expanduser().resolve()),
            }
        except Exception:  # pragma: no cover - defensywne
            _LOGGER.debug("Nie udało się wygenerować raportu guardrail", exc_info=True)
        if guardrail_payload:
            report_payload["guardrails"] = guardrail_payload
        if paper_metrics_summary is not None:
            report_payload["paper_exchange_metrics"] = paper_metrics_summary
        if live_metrics_summary:
            report_payload["live_execution_metrics"] = live_metrics_summary
        try:
            report_json = _write_report(report_root, report_payload)
            report_payload["report_json"] = str(report_json)
        except Exception:  # pragma: no cover - defensywne
            _LOGGER.debug("Nie udało się zapisać raportu E2E", exc_info=True)

    return exit_code


if __name__ == "__main__":  # pragma: no cover - punkt wejścia CLI
    sys.exit(main())
