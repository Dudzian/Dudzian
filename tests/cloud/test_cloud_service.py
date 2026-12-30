# tests/cloud/test_cloud_service.py
from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import pytest

from bot_core import cloud
from bot_core.cloud import CloudRuntimeService, CloudServerConfig
from bot_core.security.signing import build_hmac_signature, canonical_json_bytes


class _FallbackCloudRuntimeState(str, Enum):
    UNKNOWN = "unknown"


CloudRuntimeState: type[Enum] = getattr(cloud, "CloudRuntimeState", _FallbackCloudRuntimeState)


# --- Helpers ---
def _write_signed_flag(flag_path: Path, signature_path: Path, secret: bytes) -> None:
    """
    Runtime oczekuje, że plik *.sig będzie JSON-em o konkretnej strukturze.
    Ten helper zapisuje:
      - cloud_flag.json jako JSON
      - cloud_flag.sig jako minimalny JSON z HMAC-SHA256 nad bajtami cloud_flag.json

    UWAGA: celowo NIE dodajemy dodatkowych pól/aliasów, bo walidator może wymagać ścisłego schematu.
    """
    now = int(time.time())
    payload: dict[str, Any] = {
        "enabled": True,
        "issued_at": now,
        "expires_at": now + 3600,
        "version": 1,
    }

    # Stała serializacja (żeby podpis był deterministyczny)
    raw = canonical_json_bytes(payload)
    flag_path.write_bytes(raw)

    signature = build_hmac_signature(payload, key=secret)
    signature_path.write_text(json.dumps(signature, ensure_ascii=False), encoding="utf-8")


def _terminate_process(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            proc.send_signal(signal.SIGINT)
    except Exception:
        pass

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)

    proc.kill()
    proc.wait(timeout=5)


def _startup_failure(proc: subprocess.Popen[str], timeout: str) -> AssertionError:
    code = proc.poll()
    if code is None:
        return AssertionError(timeout)
    return AssertionError(
        {2: "CLOUD_CONFIG", 3: "CLOUD_START", 4: "CLOUD_SIGNATURE"}.get(code, "CLOUD_CHILD_EXIT")
    )


# --- Tests ---
def _invoke_cloud_cli(
    tmp_path: Path,
    *,
    ci_smoke: bool,
    expect_mode: str,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """
    Startuje scripts/run_cloud_service.py i czeka aż zapisze ready-file.

    Smoke i active mają oddzielne kontrakty na obu platformach.
    """
    # flag + podpis
    flag_path = Path("var/runtime/cloud_flag.json")
    signature_path = Path("var/runtime/cloud_flag.sig")
    flag_path.parent.mkdir(parents=True, exist_ok=True)

    secret = b"cloud-runtime-flag"
    _write_signed_flag(flag_path, signature_path, secret)

    env = os.environ.copy()
    env["CLOUD_RUNTIME_FLAG_SECRET"] = f"base64:{base64.b64encode(secret).decode('ascii')}"
    env.pop("BOT_CORE_LICENSE_PATH", None)
    env.pop("BOT_CORE_LICENSE_PUBLIC_KEY", None)
    # Windows runners w GitHub Actions potrafią buforować stdout pythonowego
    # subprocessu, co utrudnia diagnostykę przy ewentualnym błędzie startu.
    env.setdefault("PYTHONUNBUFFERED", "1")
    if extra_env:
        env.update(extra_env)

    # config cloud dla uruchomienia
    config_path = tmp_path / "cloud.yaml"
    config_path.write_text(
        "\n".join(
            [
                "host: 127.0.0.1",
                "port: 0",
                "runtime:",
                "  config_path: config/runtime.yaml",
                "  entrypoint: trading_gui",
                "license:",
                "  enabled: false",
                "marketplace:",
                "  refresh_interval_seconds: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    ready_file = tmp_path / "ready.json"

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    cmd = [
        sys.executable,
        "-u",
        "scripts/run_cloud_service.py",
        "--config",
        str(config_path),
        "--ready-file",
        str(ready_file),
        "--emit-stdout",
    ]
    if ci_smoke:
        cmd.append("--ci-smoke")

    proc = subprocess.Popen(
        cmd,
        # The readiness file is the IPC channel. A full undrained pipe can
        # otherwise block bootstrap, especially with a small Windows buffer.
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        creationflags=creationflags,
    )

    try:
        for _ in range(120):  # 30s
            if ready_file.exists():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.25)

        if not ready_file.exists():
            raise _startup_failure(proc, "CLOUD_READY_FILE")

        data: dict[str, Any] = {}
        for _ in range(120):
            if expect_mode == "active" and proc.poll() is not None:
                raise _startup_failure(proc, "CLOUD_READY_TIMEOUT")
            try:
                data = json.loads(ready_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise AssertionError("CLOUD_IPC") from None
            if not isinstance(data, dict):
                raise AssertionError("CLOUD_IPC")
            if expect_mode != "active" or (
                data.get("healthStatus") == "ready" and data.get("orchestratorReady") is True
            ):
                break
            time.sleep(0.25)
        else:
            raise _startup_failure(proc, "CLOUD_READY_TIMEOUT")

        runtime_cfg = data.get("runtime")
        meta = data.get("meta")
        if data.get("event") != "ready":
            raise AssertionError("CLOUD_EVENT")
        if not isinstance(runtime_cfg, dict) or runtime_cfg.get("mode") != expect_mode:
            raise AssertionError("CLOUD_MODE")
        if runtime_cfg.get("config") != str(Path("config/runtime.yaml").resolve()):
            raise AssertionError("CLOUD_PATH")
        if runtime_cfg.get("entrypoint") != "trading_gui":
            raise AssertionError("CLOUD_ENTRYPOINT")
        if (
            not isinstance(meta, dict)
            or meta.get("pid") != proc.pid
            or type(meta.get("timestamp")) is not int
            or not all(meta.get(k) for k in ("platform", "python_version", "package_version"))
        ):
            raise AssertionError("CLOUD_META")
        if ci_smoke:
            if proc.wait(timeout=10) != 0:
                raise _startup_failure(proc, "CLOUD_SMOKE")
        elif proc.poll() is not None:
            raise _startup_failure(proc, "CLOUD_READY_TIMEOUT")
        return data

    finally:
        try:
            _terminate_process(proc)
        except (OSError, subprocess.TimeoutExpired):
            raise AssertionError("CLOUD_CLEANUP") from None


@pytest.mark.integration
@pytest.mark.requires_trading_stubs
def test_cloud_cli_smoke_ready(tmp_path: Path) -> None:
    data = _invoke_cloud_cli(tmp_path, ci_smoke=True, expect_mode="smoke")
    assert data["address"] == "ci-smoke"


def test_cloud_cli_smoke_ready_handles_lightgbm_oserror(
    tmp_path: Path,
) -> None:
    data = _invoke_cloud_cli(
        tmp_path,
        ci_smoke=True,
        expect_mode="smoke",
        extra_env={"BOT_CORE_SIMULATE_BACKEND_IMPORT_OSERROR": "lightgbm"},
    )
    assert data["runtime"]["mode"] == "smoke"
    assert data["healthStatus"] == "degraded"
    assert data["orchestratorReady"] is True
    diagnostics = data.get("diagnostics", {})
    assert diagnostics.get("reason") == "simulated_backend_import_oserror"
    assert "lightgbm" in diagnostics.get("simulatedBackends", [])


def test_cloud_cli_smoke_ready_does_not_import_bot_core_cloud(tmp_path: Path) -> None:
    guard_dir = tmp_path / "import_guard"
    guard_dir.mkdir(parents=True, exist_ok=True)
    (guard_dir / "sitecustomize.py").write_text(
        "\n".join(
            [
                "import builtins",
                "_orig_import = builtins.__import__",
                "def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):",
                "    if name == 'bot_core.cloud' or name.startswith('bot_core.cloud.'):",
                "        raise RuntimeError('bot_core.cloud import forbidden in ci-smoke')",
                "    return _orig_import(name, globals, locals, fromlist, level)",
                "builtins.__import__ = _guarded_import",
            ]
        ),
        encoding="utf-8",
    )
    pythonpath = str(guard_dir)
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath = f"{pythonpath}{os.pathsep}{existing_pythonpath}"

    data = _invoke_cloud_cli(
        tmp_path,
        ci_smoke=True,
        expect_mode="smoke",
        extra_env={"PYTHONPATH": pythonpath},
    )
    assert data["event"] == "ready"
    assert data["runtime"]["mode"] == "smoke"


@pytest.mark.integration
@pytest.mark.requires_trading_stubs
def test_cloud_cli_serves_core_services(tmp_path: Path) -> None:
    data = _invoke_cloud_cli(tmp_path, ci_smoke=False, expect_mode="active")
    assert data["event"] == "ready"


def test_cloud_runtime_state_importable() -> None:
    assert CloudRuntimeState is not None


def test_cloud_runtime_service_smoke() -> None:
    cfg = CloudServerConfig(host="127.0.0.1", port=0)  # type: ignore[call-arg]
    svc = CloudRuntimeService(cfg)  # type: ignore[call-arg]
    assert svc is not None
