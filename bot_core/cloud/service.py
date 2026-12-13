"""Serwis udostępniający runtime gRPC w trybie cloud."""

from __future__ import annotations

from contextlib import ExitStack
import json
import logging
import os
import platform
import sys
import time
from importlib import metadata
import threading
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Mapping, Protocol, TypedDict

import grpc

from bot_core.api.server import LocalRuntimeContext, LocalRuntimeServer, build_local_runtime_context
from bot_core.cloud.config import (
    CloudConfigError,
    CloudServerConfig,
    CloudServerTlsConfig,
    _index_allowed_clients,
    validate_cloud_bind_host,
)
from bot_core.cloud.orchestrator import CloudOrchestrator
from bot_core.cloud.security import (
    CloudAuthInterceptor,
    CloudAuthServicer,
    CloudSecurityError,
    CloudSecurityManager,
)
from bot_core.generated import trading_pb2_grpc
from bot_core.runtime.startup import StartupCancelled, StartupGate
from bot_core.security.cloud_tls import read_cloud_ca, read_cloud_identity
from bot_core.security.license_service import LicenseService


LOGGER = logging.getLogger(__name__)

GrpcRegistrar = Callable[[grpc.Server, LocalRuntimeContext], None]


class _ContextBuilder(Protocol):
    def __call__(
        self, *, config_path: str | Path, entrypoint: str | None
    ) -> LocalRuntimeContext: ...


class _ReadyRuntime(TypedDict):
    config: str
    entrypoint: str | None
    mode: str


class _ReadyPayload(TypedDict):
    event: str
    address: str | None
    healthStatus: object
    orchestratorReady: object
    runtime: _ReadyRuntime
    security: dict[str, bool | int]
    marketplace: dict[str, bool | int]
    meta: dict[str, str | int]


ReadyPublisher = Callable[[Mapping[str, object], StartupGate], None]


def _server_credentials(tls: CloudServerTlsConfig | None) -> grpc.ServerCredentials | None:
    if tls is None:
        return None
    if tls.require_client_auth != (tls.client_ca_path is not None):
        raise CloudConfigError("Cloud mTLS wymaga jawnego zestawu zaufanych CA klientów.")
    try:
        chain, private_key = read_cloud_identity(
            tls.certificate_path, tls.private_key_path, tls.private_key_password_env
        )
        client_ca = read_cloud_ca(tls.client_ca_path) if tls.client_ca_path is not None else None
        credentials: grpc.ServerCredentials = grpc.ssl_server_credentials(
            ((private_key, chain),),
            root_certificates=client_ca,
            require_client_auth=tls.require_client_auth,
        )
    except (OSError, ValueError) as exc:
        raise CloudConfigError("Nie można skonfigurować poświadczeń transportu Cloud TLS.") from exc
    return credentials


class CloudRuntimeService:
    """Bootstraper serwera gRPC uruchamianego za flagą cloudową."""

    def __init__(
        self,
        config: CloudServerConfig,
        *,
        context_builder: _ContextBuilder = build_local_runtime_context,
        license_service: LicenseService | None = None,
        ready_hook: Callable[[Mapping[str, object]], None] | None = None,
        ready_publisher: ReadyPublisher | None = None,
        health_probe_path: str | Path | None = None,
    ) -> None:
        self._config = config
        self._context_builder = context_builder
        self._license_service = license_service
        self._context: LocalRuntimeContext | None = None
        self._server: LocalRuntimeServer | None = None
        self._orchestrator: CloudOrchestrator | None = None
        self._address: str | None = None
        self._registrars: list[GrpcRegistrar] = []
        self._lock = threading.Lock()
        self._health_lock = threading.Lock()
        self._health_write_lock = threading.Lock()
        self._security_manager: CloudSecurityManager | None = None
        if ready_hook is not None and ready_publisher is not None:
            raise ValueError("Podaj jeden mechanizm publikowania gotowości Cloud.")
        self._ready_hook = ready_hook
        self._ready_publisher = ready_publisher
        self._health_path = Path(health_probe_path).expanduser() if health_probe_path else None
        self._health_snapshot: dict[str, object] = {"status": "stopped"}
        self._health_startup: StartupGate | None = None
        self._starting = False
        self._start_generation = 0
        self._metrics_generation: int | None = None
        self._startup: StartupGate | None = None
        self._closed = False

    @property
    def address(self) -> str | None:
        return self._address

    @property
    def context(self) -> LocalRuntimeContext | None:
        return self._context

    def register_servicer(self, registrar: GrpcRegistrar) -> None:
        with self._lock:
            self._registrars.append(registrar)
            server, context, startup = self._server, self._context, self._startup
        if server is not None and context is not None and startup is not None:
            try:
                startup.run(registrar, server.grpc_server, context)
            except StartupCancelled:
                return

    @property
    def security_manager(self) -> CloudSecurityManager | None:
        return self._security_manager

    @property
    def health_snapshot(self) -> Mapping[str, object]:
        with self._health_lock:
            return dict(self._health_snapshot)

    def start(self) -> None:
        bind_host = validate_cloud_bind_host(self._config.host)
        startup = StartupGate()
        with self._lock:
            if self._closed:
                raise RuntimeError("CloudRuntimeService został zamknięty.")
            if self._server is not None or self._starting:
                return
            self._start_generation += 1
            generation = self._start_generation
            self._startup = startup
            self._starting = True

        context: LocalRuntimeContext | None = None
        try:
            with ExitStack() as attempt:
                startup.run(_index_allowed_clients, self._config.security.allowed_clients)
                credentials = startup.run(_server_credentials, self._config.tls)
                startup.run(self._maybe_attach_license, startup)
                runtime_cfg = self._config.runtime
                context = startup.run(
                    self._context_builder,
                    config_path=runtime_cfg.config_path,
                    entrypoint=runtime_cfg.entrypoint,
                )
                attempt.callback(self._close_context, context)
                with self._lock:
                    startup.check()
                    self._context = context
                    self._update_health(
                        startup=startup,
                        status="starting",
                        address=None,
                        orchestrator_ready=False,
                        context_error=False,
                    )
                self._flush_health()
                bind_cancellation = getattr(context, "bind_start_cancellation", None)
                if callable(bind_cancellation):
                    startup.run(bind_cancellation, startup)
                startup.run(context.start)

                security_manager = startup.run(self._ensure_security_manager, generation, startup)
                attempt.callback(self._discard_security_manager, security_manager)
                interceptors: list[grpc.ServerInterceptor] = []
                if security_manager and security_manager.requires_handshake:
                    interceptors.append(CloudAuthInterceptor(security_manager))
                server = startup.run(
                    LocalRuntimeServer,
                    context,
                    host=bind_host,
                    port=self._config.port,
                    max_workers=self._config.max_workers,
                    interceptors=interceptors or None,
                    server_credentials=credentials,
                )
                attempt.callback(server.stop, 0.5)
                if security_manager:
                    owned_context = context
                    startup.run(
                        trading_pb2_grpc.add_CloudAuthServiceServicer_to_server,
                        CloudAuthServicer(
                            security_manager,
                            health_headers_provider=lambda: owned_context.cloud_health_headers,
                        ),
                        server.grpc_server,
                    )
                with self._lock:
                    registrars = tuple(self._registrars)
                for registrar in registrars:
                    startup.run(registrar, server.grpc_server, context)

                marketplace_interval = (
                    self._config.marketplace.refresh_interval_seconds
                    if self._config.marketplace.auto_reload
                    else 0
                )
                orchestrator = startup.run(
                    CloudOrchestrator,
                    context,
                    marketplace_refresh_interval=marketplace_interval,
                    health_hook=lambda snapshot: self._on_orchestrator_health(snapshot, generation),
                    metrics_publisher=lambda publish: self._publish_orchestrator_metrics(
                        generation, publish
                    ),
                )
                attempt.callback(orchestrator.stop)
                bind_cancellation = getattr(orchestrator, "bind_start_cancellation", None)
                if callable(bind_cancellation):
                    startup.run(bind_cancellation, startup)
                startup.run(setattr, context, "cloud_orchestrator", orchestrator)
                startup.run(orchestrator.start)
                startup.check()
                address = server.address
                snapshot = startup.run(orchestrator.health_snapshot)
                bind_cancellation = getattr(server, "bind_start_cancellation", None)
                if callable(bind_cancellation):
                    startup.run(bind_cancellation, startup)
                startup.run(server.start)
                with self._lock:
                    startup.check()
                    self._server = server
                    self._address = address
                    self._orchestrator = orchestrator
                    self._starting = False
                    attempt.pop_all()
        except StartupCancelled:
            return
        except BaseException:
            with self._lock:
                if generation == self._start_generation and context is not None:
                    self._context = None
                    self._update_health(
                        status="degraded",
                        address=None,
                        orchestrator_ready=False,
                        context_error=True,
                    )
            raise
        finally:
            with self._lock:
                if generation == self._start_generation and self._server is None:
                    self._starting = False
                    self._startup = None
            if context is not None or startup.is_cancelled():
                self._flush_health()

        self._publish_context_health(
            generation, startup, status="listening", address=address, orchestrator_ready=False
        )
        self._on_orchestrator_health(snapshot, generation)
        self._publish_context_health(
            generation, startup, status="ready", orchestrator_ready=True, address=address
        )

    def stop(self) -> None:
        """Accept cancellation. A pending start still owns and releases its resources."""
        self._stop(terminal=False)

    def close(self) -> None:
        """Stop the service and refuse future starts."""
        self._stop(terminal=True)

    def _stop(self, *, terminal: bool) -> None:
        with self._lock:
            if terminal:
                self._closed = True
            self._start_generation += 1
            if self._startup is not None:
                self._startup.cancel()
                self._startup = None
            server = self._server
            orchestrator = self._orchestrator
            context = self._context
            starting = self._starting
            self._server = None
            self._orchestrator = None
            self._context = None
            self._address = None
            self._starting = False
            security_manager = self._security_manager
            self._security_manager = None
            has_health = "updatedAt" in self.health_snapshot
            if starting or has_health:
                self._update_health(status="stopped", address=None, orchestrator_ready=False)

        if starting:
            return
        if has_health:
            self._flush_health()
        with ExitStack() as cleanup:
            if context is not None:
                cleanup.callback(self._close_context, context)
                context.cloud_health_headers = {}
            if security_manager is not None:
                cleanup.callback(security_manager.close)
            if orchestrator is not None:
                cleanup.callback(orchestrator.stop)
            if server is not None:
                cleanup.callback(server.stop, 0.5)

    def wait(self) -> None:
        server = self._server
        if server is not None:
            server.wait()

    # --- helpers -------------------------------------------------------------
    @staticmethod
    def _close_context(context: LocalRuntimeContext) -> None:
        close = getattr(context, "close", None)
        if callable(close):
            close()
        else:
            context.stop()

    def _discard_security_manager(self, security_manager: CloudSecurityManager | None) -> None:
        if security_manager is None:
            return
        with self._lock:
            if self._security_manager is security_manager:
                self._security_manager = None
        security_manager.close()

    def _maybe_attach_license(self, startup: StartupGate) -> None:
        cfg = self._config.license
        if not cfg.enabled:
            return
        if cfg.bundle_path is None:
            raise CloudSecurityError("Włączona licencja cloud wymaga ścieżki pakietu.")
        try:
            verifier = startup.run(self._get_license_service)
            snapshot = startup.run(
                verifier.load_from_file,
                cfg.bundle_path,
                expected_hwid=cfg.expected_hwid,
                require_license_id=True,
            )
        except StartupCancelled:
            raise
        except Exception as exc:
            raise CloudSecurityError(
                "Nie udało się zweryfikować wymaganej licencji cloud."
            ) from exc
        if not getattr(getattr(snapshot, "capabilities", None), "license_id", None):
            raise CloudSecurityError("Wymagana licencja cloud nie ma poprawnej tożsamości.")

    def _get_license_service(self) -> LicenseService:
        verifier = self._license_service
        if verifier is not None:
            return verifier
        verifier = LicenseService()
        with self._lock:
            if self._license_service is None:
                self._license_service = verifier
            return self._license_service

    def _ensure_security_manager(
        self, generation: int | None = None, startup: StartupGate | None = None
    ) -> CloudSecurityManager | None:
        security_cfg = self._config.security
        if not security_cfg.allowed_clients:
            if security_cfg.require_handshake:
                raise CloudSecurityError("Wymagany handshake cloud ma pustą allowlistę klientów.")
            return None
        with self._lock:
            if generation is not None and generation != self._start_generation:
                return None
            existing = self._security_manager
        if existing is not None:
            existing.refresh_allowed_clients(security_cfg.allowed_clients)
            return existing
        verifier = self._license_service
        if verifier is None and any(
            entry.license_bundle_path is not None for entry in security_cfg.allowed_clients
        ):
            verifier = self._get_license_service()
        with self._lock:
            if generation is not None and generation != self._start_generation:
                return None
        manager = (
            startup.run(CloudSecurityManager, security_cfg, license_service=verifier)
            if startup is not None
            else CloudSecurityManager(security_cfg, license_service=verifier)
        )
        with self._lock:
            if generation is None or generation == self._start_generation:
                self._security_manager = manager
        return manager

    def _emit_ready_event(self, startup: StartupGate, payload: _ReadyPayload) -> None:
        ready_hook, publisher = self._ready_hook, self._ready_publisher
        if ready_hook is None and publisher is None:
            return
        try:
            LOGGER.info(
                "About to emit ready",
                extra={
                    "address": payload["address"],
                    "status": payload.get("healthStatus"),
                    "mode": payload["runtime"]["mode"],
                },
            )
            if publisher is not None:
                startup.run(publisher, payload, startup)
            elif ready_hook is not None:
                startup.run(ready_hook, payload)
            LOGGER.info(
                "Emitted ready",
                extra={
                    "address": payload["address"],
                    "status": payload.get("healthStatus"),
                    "mode": payload["runtime"]["mode"],
                },
            )
        except StartupCancelled:
            return
        except Exception:  # pragma: no cover - handler zewnętrzny
            LOGGER.debug("Ready hook zgłosił wyjątek", exc_info=True)

    def _build_ready_payload(
        self, address: str, health_snapshot: Mapping[str, object]
    ) -> _ReadyPayload:
        security_cfg = self._config.security
        try:
            pkg_version = metadata.version("dudzian-bot")
        except metadata.PackageNotFoundError:  # pragma: no cover - środowiska deweloperskie
            pkg_version = "unknown"
        return {
            "event": "ready",
            "address": address,
            "healthStatus": health_snapshot.get("status"),
            "orchestratorReady": health_snapshot.get("orchestrator_ready"),
            "runtime": {
                "config": str(self._config.runtime.config_path),
                "entrypoint": self._config.runtime.entrypoint,
                "mode": "active",
            },
            "security": {
                "handshakeRequired": bool(security_cfg.require_handshake),
                "allowedClients": len(security_cfg.allowed_clients),
            },
            "marketplace": {
                "autoReload": bool(self._config.marketplace.auto_reload),
                "refreshInterval": int(self._config.marketplace.refresh_interval_seconds),
            },
            "meta": {
                "pid": os.getpid(),
                "platform": platform.platform(),
                "python_version": sys.version,
                "timestamp": int(time.time()),
                "package_version": pkg_version,
            },
        }

    def _update_health(self, *, startup: StartupGate | None = None, **updates: object) -> None:
        with self._health_lock:
            snapshot = dict(self._health_snapshot)
            snapshot.update(updates)
            snapshot["updatedAt"] = datetime.now(timezone.utc).isoformat()
            self._health_snapshot = snapshot
            self._health_startup = startup

    def _flush_health(self) -> None:
        path = self._health_path
        if path is None:
            return
        # A single writer catches up with changes made during I/O. Other callers need not wait.
        while self._health_write_lock.acquire(blocking=False):
            try:
                with self._health_lock:
                    snapshot, startup = self._health_snapshot, self._health_startup
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, delete=False
                ) as staged:
                    temporary = Path(staged.name)
                    try:
                        staged.write(json.dumps(snapshot, ensure_ascii=False, indent=2))
                        staged.close()
                        with self._health_lock:
                            if snapshot is not self._health_snapshot:
                                continue
                        if startup is None:
                            temporary.replace(path)
                        else:
                            startup.run(temporary.replace, path)
                    finally:
                        temporary.unlink(missing_ok=True)
            except StartupCancelled:
                pass
            except OSError:  # pragma: no cover - diagnostyka środowiska
                LOGGER.debug("Nie udało się zapisać pliku health probe", exc_info=True)
                return
            finally:
                self._health_write_lock.release()
            with self._health_lock:
                if snapshot is self._health_snapshot:
                    return

    def _publish_context_health(
        self, generation: int, startup: StartupGate, **updates: object
    ) -> None:
        with self._lock:
            address = self._address
            if generation != self._start_generation or self._context is None or address is None:
                return
            self._update_health(startup=startup, **updates)
            health = self.health_snapshot
        self._flush_health()
        if self._ready_hook is None and self._ready_publisher is None:
            return
        payload = self._build_ready_payload(address, health)
        self._emit_ready_event(startup, payload)

    def _publish_orchestrator_metrics(self, generation: int, publish: Callable[[], None]) -> None:
        # The first publication of the new generation takes over the gauges.
        # The previous owner can still publish its stopped state in the meantime.
        # Only in-memory gauge updates run while the ownership lock is held.
        with self._lock:
            if generation == self._start_generation:
                self._metrics_generation = generation
            if generation == self._metrics_generation:
                publish()

    def _on_orchestrator_health(self, snapshot: Mapping[str, object], generation: int) -> None:
        with self._lock:
            if generation != self._start_generation or self._orchestrator is None:
                return
            context = self._context
            self._update_health(startup=self._startup, orchestrator=snapshot)
        # The context owns its headers even if a new Cloud generation wins concurrently.
        if context is not None:
            context.cloud_health_headers = _build_cloud_health_headers(snapshot)
        self._flush_health()


def _build_cloud_health_headers(snapshot: Mapping[str, object]) -> dict[str, str]:
    headers: dict[str, str] = {}
    if "_health" in snapshot:
        headers["x-bot-cloud-health"] = "1" if snapshot.get("_health") else "0"
    if snapshot.get("_lastError"):
        headers["x-bot-cloud-last-error"] = str(snapshot.get("_lastError"))
    return headers


__all__ = ["CloudRuntimeService", "GrpcRegistrar"]
