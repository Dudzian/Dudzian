"""One disposable job, one locked payload. No project installation or site startup."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import urllib.request
import zipfile

LOCK = "f4485c09bdcc48813589753f5ec45871a101ceed0d7642c045ae63b16fa33e51"
CHA = (
    "tests/licensing/test_cha_root_proof_signed_attempt.py"
    "::test_windows_credential_manager_custody_lifecycle_and_spawned_finalization"
)
JOBS = ("winvault", "winvault-cha")
BOUNDARY = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_REPOSITORY": "Dudzian/Dudzian",
    "RUNNER_ENVIRONMENT": "github-hosted",
    "RUNNER_OS": "Windows",
    "RUNNER_ARCH": "X64",
    "GITHUB_RUN_ATTEMPT": "1",
    "E2_MODE": "synthetic-session",
}
WINDOWS_ENV = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "USERNAME",
    "COMPUTERNAME",
    "USERDOMAIN",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMDATA",
    "PROCESSOR_ARCHITECTURE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PATHEXT",
)


def require(ok: object) -> None:
    if not ok:
        raise RuntimeError("WinVault gate denied")


def identity(job: str) -> str:
    env = os.environ
    require(job in JOBS and env["GITHUB_JOB"] == job)
    require(all(env.get(k) == v for k, v in BOUNDARY.items()))
    require(env["E2_PREFLIGHT"] == env["E2_SOURCE"] == env["E2_VERIFIED"])
    require(re.fullmatch("[0-9a-f]{40}", env["E2_SOURCE"]))
    require(re.fullmatch("[1-9][0-9]*", env["GITHUB_RUN_ID"]))
    return "|".join((job, env["E2_SOURCE"], env["GITHUB_RUN_ID"], LOCK))


def runtime(job: str) -> str:
    token = identity(job)
    require_no_ml()
    require(__debug__ and sys.flags.isolated and sys.flags.no_site)
    require(sys.platform == "win32" and sys.version_info[:3] == (3, 11, 9))
    require(platform.machine().upper() == "AMD64" and struct.calcsize("P") == 8)
    require(not os.environ.get("PROCESSOR_ARCHITEW6432"))
    require(os.environ["USERNAME"].lower() == "runneradmin")
    require(os.environ["COMPUTERNAME"] and os.environ["USERDOMAIN"] == os.environ["COMPUTERNAME"])
    require(Path(os.environ["USERPROFILE"]) == Path(r"C:\Users\runneradmin"))
    return token


def authorize(job: str) -> None:
    # Accidental re-entry guard, not a capability against a hostile same-user process.
    expected = runtime(job)
    require(Path("../ready").read_text(encoding="ascii") == expected)
    require(Path(__file__).resolve().parents[2] == Path.cwd().resolve())


def pins(job: str, data: bytes) -> dict[str, tuple[str, str]]:
    require(job in JOBS and hashlib.sha256(data).hexdigest() == LOCK)
    selected = {}
    for line in data.decode("ascii").splitlines():
        group, url, digest = line.split()
        require(group in ("probe", "cha") and re.fullmatch("[0-9a-f]{64}", digest))
        require(
            re.fullmatch(r"https://files\.pythonhosted\.org/packages/[a-f0-9/]+/[\w.-]+\.whl", url)
        )
        if group == "probe" or job == "winvault-cha":
            name = url.rsplit("/", 1)[1]
            require(name not in selected)
            selected[name] = url, digest
    require(len(selected) == (10 if job == "winvault" else 30))
    return selected


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise PermissionError("Wheel redirect denied")


def download(url: str) -> bytes:
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(url, timeout=30) as response:
        require(response.geturl() == url and response.status == 200)
        return bytes(response.read(32 * 1024 * 1024))


def install(job: str, lock: bytes, root: Path) -> None:
    # Only import payloads from this closed wheel set. No resolver, builds,
    # entry-point generation, .pth execution, user site or existing target.
    unpack(pins(job, lock), root)


def unpack(selected: dict[str, tuple[str, str]], root: Path) -> None:
    root.mkdir()
    for name, (url, digest) in selected.items():
        data = download(url)
        require(hashlib.sha256(data).hexdigest() == digest)
        with zipfile.ZipFile(io.BytesIO(data)) as wheel:
            for item in wheel.infolist():
                parts = item.filename.split("/")
                require(not {"..", "."}.intersection(parts) and parts[0])
                require(":" not in item.filename and "\\" not in item.filename)
                if item.is_dir() or parts[0].endswith(".data") or item.filename.endswith(".pth"):
                    continue
                target = root.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    payload = wheel.read(item)
                    require(stream.write(payload) == len(payload))
        print("WHEEL_VERIFIED", name, digest, flush=True)


def expected_lines(job: str) -> list[str]:
    if job == "winvault-cha":
        return ["CHA_NATIVE_PASSED"]
    require(job == "winvault")
    lines = []
    for action in ("empty", "write", "read", "restart", "cleanup"):
        count = 2 if action == "read" else 1
        lines.append("VAULT_BEGIN " + action)
        lines.extend([f"VAULT_EXIT {action} ZERO"] * count)
        lines.extend(["VAULT_REAPED " + action, "VAULT_IPC_COMPLETE " + action] * count)
        lines.append("VAULT_COMPLETE " + action)
    return lines


def evidence(job: str, result: subprocess.CompletedProcess[bytes]) -> None:
    lines = result.stdout.decode("ascii").splitlines()
    expected = expected_lines(job)
    for line in lines[:40]:
        if line in expected or re.fullmatch(
            r"VAULT_WORKER (BACKEND|CHECK_EMPTY|EMPTY_IPC|OWNERSHIP|DELETE|VERIFY_ABSENCE|"
            r"CLEANUP_IPC|DEPOSIT_IPC|CREATE|READ|OTHER_USER|DISABLED|REPLY_IPC|REDACTION)"
            r"|VAULT_EXIT (empty|write|read|restart|cleanup) (TIMEOUT|NONZERO)",
            line,
        ):
            print(line)
    require(result.returncode == 0 and not result.stderr and lines == expected)


def run(job: str) -> None:
    token = runtime(job)
    base = Path.cwd()
    source = base / "source"
    lock = (source / "tests/update/winvault.lock").read_bytes()
    install(job, lock, base / "lib")
    env = {
        k: os.environ[k]
        for k in (
            *BOUNDARY,
            "GITHUB_JOB",
            "E2_SOURCE",
            "E2_PREFLIGHT",
            "E2_VERIFIED",
            "GITHUB_RUN_ID",
            *WINDOWS_ENV,
        )
        if k in os.environ
    }
    env["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + str(Path(env["SYSTEMROOT"]) / "System32")
    )
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    with (base / "ready").open("x", encoding="ascii") as ready:
        ready.write(token)
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "tests/update/winvault_gate.py", "child"],
        cwd=source,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=420,
    )
    evidence(job, child)


def require_no_ml() -> None:
    require(not any(name.lower().split(".")[0] == "lightgbm" for name in sys.modules.copy()))
    require(importlib.util.find_spec("lightgbm") is None)


def deny_network(event: str, args: tuple[object, ...]) -> None:
    if event == "import" and str(args[0]).lower().split(".")[0] == "lightgbm":
        raise PermissionError("LightGBM forbidden during native validation")
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("No network during native validation")


class CHAReports:
    def __init__(self) -> None:
        self.nodes: list[str] = []
        self.results: list[tuple[str, str, str]] = []

    def pytest_collection_finish(self, session) -> None:
        self.nodes = [item.nodeid for item in session.items]
        if session.testsfailed:
            return  # Preserve pytest import diagnostics. Nonzero status still denies success.
        require(self.nodes == [CHA])

    def pytest_runtest_logreport(self, report) -> None:
        self.results.append((report.nodeid, report.when, report.outcome))

    def validate(self, status: int) -> None:
        require(status == 0 and self.nodes == [CHA])
        require(self.results == [(CHA, p, "passed") for p in ("setup", "call", "teardown")])


def cha_paths() -> None:
    lib = Path.cwd().parent / "lib"
    sys.path.extend([str(lib), str(Path.cwd()), str(lib / "win32"), str(lib / "win32/lib")])


def cha_origins() -> dict[str, str]:
    require(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    source = Path.cwd().resolve()
    lib = source.parent / "lib"
    runtime_root = Path(sys.base_prefix).resolve()
    stdlib = Path(os.__file__).resolve().parent
    runtime_paths = {runtime_root / "python311.zip", stdlib.parent / "python311.zip"}
    if sys.platform == "win32":
        runtime_paths.add(runtime_root)

    def check(path: str) -> Path:
        resolved = Path(path).resolve()
        require(
            resolved.is_relative_to(source)
            or resolved.is_relative_to(lib)
            or resolved in runtime_paths
            or (
                (resolved.is_relative_to(stdlib) or resolved.is_relative_to(runtime_root / "DLLs"))
                and "site-packages" not in resolved.parts
                and "dist-packages" not in resolved.parts
            )
        )
        return resolved

    for entry in sys.path:
        check(entry)
    inventory = {}
    for name, module in sys.modules.copy().items():
        for entry in getattr(module, "__path__", ()):
            check(entry)
        filename = getattr(module, "__file__", None)
        if filename:
            origin = check(filename)
            if name.split(".")[0] in ("tests", "bot_core", "deployment"):
                require(origin.is_relative_to(source))
            if origin.is_relative_to(source.parent):
                inventory[name] = origin.relative_to(source.parent).as_posix()
    return inventory


def cha() -> None:
    import pytest

    reports = CHAReports()
    status = pytest.main(
        ["--noconftest", "-p", "no:terminal", "-p", "no:cacheprovider", CHA], plugins=[reports]
    )
    reports.validate(status)
    cha_origins()
    print("CHA_NATIVE_PASSED")


def child_main(job: str) -> None:
    authorize(job)
    if job == "winvault":
        lib = Path.cwd().parent / "lib"
        sys.path.extend([str(lib), str(Path.cwd())])
        require_no_ml()
        from tests.update.winvault_probe import _vault

        _vault()
    else:
        cha_paths()
        require_no_ml()
        cha_origins()
        cha()


# Windows spawn reloads this main file in each interpreter. Set up only
# pywin32's reviewed DLL directory, without executing any site .pth files.
if __name__ in ("__main__", "__mp_main__"):
    try:
        job_id = os.environ["GITHUB_JOB"]
        if __name__ == "__main__" and sys.argv[1:] == []:
            run(job_id)
            print("WINVAULT PASSED", job_id)
        else:
            authorize(job_id)
            sys.addaudithook(deny_network)
            if job_id == "winvault-cha":
                dll_dir = getattr(os, "add_dll_directory")(
                    str(Path.cwd().parent / "lib/pywin32_system32")
                )
            if __name__ == "__main__":
                require(sys.argv[1:] == ["child"])
                child_main(job_id)
    except BaseException:
        print("WINVAULT FAILED")
        raise SystemExit(1) from None
