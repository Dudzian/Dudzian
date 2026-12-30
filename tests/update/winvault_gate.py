"""One disposable job, one locked payload. No project installation or site startup."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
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
            r"CLEANUP_IPC|DEPOSIT_IPC|DEPOSIT_ACK|CREATE|READ|OTHER_USER|DISABLED|REPLY_IPC|REDACTION|CLOSE)"
            r"|VAULT_IPC_FAIL (empty|write|read|restart|cleanup) "
            r"(TIMEOUT|MISSING|HEADER|BODY|LENGTH|OVERSIZE|WITNESS|EXTRA|EXTRA_EMPTY|NO_EOF|"
            r"READ|ACK|START|LAUNCH|CLOSE|REAP|UNRESOLVED)"
            r"|VAULT_EXIT (empty|write|read|restart|cleanup) (TIMEOUT|NONZERO)",
            line,
        ):
            print(line)
    require(result.returncode == 0 and not result.stderr and lines == expected)


_CAPTURE_LIMIT = 16384
_CAPTURE_POLL = 0.01
_STOP_SECONDS = 1.0
_LAUNCH_WAIT_SECONDS = 15.0
_LAUNCH_GRANT = b"\x01"


class _LaunchOwner:
    def __init__(self):
        self.child = None
        self.attempted = False
        self.returned = False
        self.interrupted = False

    @contextmanager
    def watch_interrupts(self):
        previous = {}

        def interrupt(signum, frame):
            self.interrupted = True

        try:
            for signum in (signal.SIGINT, getattr(signal, "SIGBREAK", None)):
                if signum is not None:
                    previous[signum] = signal.signal(signum, interrupt)
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


class _OwnedPopen(subprocess.Popen):
    def __init__(self, owner, *args, **kwargs):
        # Register the object before CPython can enter CreateProcess/fork.
        # If __init__ raises after creation, the supervisor still has the
        # partially initialized object for bounded stop attempts.
        owner.child = self
        owner.attempted = True
        super().__init__(*args, **kwargs)
        owner.returned = True


def _grant_launch(child):
    stream = child.stdin
    require(stream is not None)
    try:
        # One unbuffered write to a fresh pipe. An exception can occur after
        # delivery. Never retry; close once and let the caller fail and stop.
        require(stream.write(_LAUNCH_GRANT) == len(_LAUNCH_GRANT))
    finally:
        stream.close()


def _launch_reader(fd):
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)

        def read(size):
            # There is only one reader of this anonymous byte pipe. Read no
            # more than the bytes PeekNamedPipe reports as available.
            try:
                available, _ = _winapi.PeekNamedPipe(handle)
                if not available:
                    return None
                data, status = _winapi.ReadFile(handle, min(size, available), False)
                require(status == 0 and data)
                return data
            except OSError as exc:
                if exc.winerror == _winapi.ERROR_BROKEN_PIPE:
                    return b""
                raise

        return read

    require(stat.S_ISFIFO(os.fstat(fd).st_mode))
    os.set_blocking(fd, False)

    def read(size):
        try:
            return os.read(fd, size)
        except BlockingIOError:
            return None

    return read


def _await_launch_grant():
    deadline = time.monotonic() + _LAUNCH_WAIT_SECONDS
    read = _launch_reader(sys.stdin.fileno())
    grant = b""
    while time.monotonic() < deadline:
        chunk = read(len(_LAUNCH_GRANT) + 1 - len(grant))
        require(time.monotonic() < deadline)
        if chunk == b"":
            require(grant == _LAUNCH_GRANT)
            return
        if chunk is None:
            time.sleep(min(_CAPTURE_POLL, max(0, deadline - time.monotonic())))
        else:
            grant += chunk
            require(grant == _LAUNCH_GRANT)
    require(False)


def _bounded_child(argv, cwd, env, timeout=420):
    """Capture at most two small streams; never wait for an inherited pipe EOF forever."""
    deadline = time.monotonic() + timeout
    owner = _LaunchOwner()
    with owner.watch_interrupts():
        return _capture_child(owner, argv, cwd, env, deadline)


def _capture_child(owner, argv, cwd, env, deadline):
    capture_lock = threading.Lock()
    streams = {}
    failures = set()
    ready = {name: threading.Event() for name in ("stdout", "stderr")}

    def check_time():
        require(not owner.interrupted and time.monotonic() < deadline)

    def fail(name):
        with capture_lock:
            failures.add(name)

    def collect(name, stream):
        data = bytearray()
        try:
            ready[name].set()
            while len(data) <= _CAPTURE_LIMIT:
                chunk = stream.read(min(4096, _CAPTURE_LIMIT + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            else:
                fail(name)
        except BaseException:
            fail(name)
        finally:
            try:
                stream.close()
            except BaseException:
                fail(name)
            with capture_lock:
                streams[name] = bytes(data)

    try:
        check_time()
        child = _OwnedPopen(
            owner,
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            close_fds=True,
        )
        check_time()
        require(owner.child is child and owner.returned and child.pid is not None)
        if sys.platform == "win32":
            require(getattr(child, "_handle", None) is not None)
        threads = [
            threading.Thread(target=collect, args=(name, stream), daemon=True)
            for name, stream in (("stdout", child.stdout), ("stderr", child.stderr))
        ]
        for thread in threads:
            check_time()
            thread.start()
        for event in ready.values():
            check_time()
            require(event.wait(max(0, deadline - time.monotonic())))
        with capture_lock:
            # Publication of a reader failure and the grant are serialized.
            # The last check is adjacent to the one-byte commit to the pipe.
            require(not failures and child.poll() is None)
            check_time()
            _grant_launch(child)
        while True:
            check_time()
            status = child.poll()
            with capture_lock:
                require(not failures)
                if status is not None and len(streams) == 2:
                    check_time()
                    return subprocess.CompletedProcess(
                        argv, status, streams["stdout"], streams["stderr"]
                    )
            time.sleep(min(_CAPTURE_POLL, max(0, deadline - time.monotonic())))
    except BaseException:
        if owner.child is not None:
            _stop_child(owner.child)
        raise


def _stop_child(child):
    """Only the directly owned process is signalled; no PID or descendant sweep."""
    try:
        if child.stdin is not None:
            child.stdin.close()
    except BaseException:
        pass
    try:
        if child.poll() is not None:
            return True
    except BaseException:
        pass
    for name in ("terminate", "kill"):
        try:
            getattr(child, name)()
        except BaseException:
            pass
        try:
            if type(child.wait(timeout=_STOP_SECONDS)) is int:
                return True
        except BaseException:
            pass
    return False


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
    if job == "winvault":
        qualification = _bounded_child(
            [sys.executable, "-I", "-S", "-B", "tests/update/winvault_gate.py", "qualify"],
            cwd=source,
            env=env,
            timeout=120,
        )
        require(
            qualification.returncode == 0
            and not qualification.stderr
            and qualification.stdout
            in (b"WINVAULT SYNTHETIC PASSED\n", b"WINVAULT SYNTHETIC PASSED\r\n")
        )
        print("WINVAULT SYNTHETIC PASSED", flush=True)
    child = _bounded_child(
        [sys.executable, "-I", "-S", "-B", "tests/update/winvault_gate.py", "child"],
        cwd=source,
        env=env,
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
        # Isolated probe only: never let multiprocessing's atexit hook perform
        # an implicit join without a timeout after an interrupted failure.
        import atexit
        import multiprocessing.util

        atexit.unregister(multiprocessing.util._exit_function)
        multiprocessing.util._exiting = True
        lib = Path.cwd().parent / "lib"
        sys.path.extend([str(lib), str(Path.cwd())])
        require_no_ml()
        from tests.update.winvault_probe import _vault

        try:
            _vault()
        except BaseException:
            # An unresolved child is a denial, never a cleanup claim. Retry
            # an interrupted emergency exit; stdlib's implicit join is disarmed.
            try:
                print("WINVAULT FAILED", flush=True)
            except BaseException:
                pass
            for _ in range(2):
                try:
                    os._exit(1)
                except BaseException:
                    pass
            raise SystemExit(1) from None
    else:
        cha_paths()
        require_no_ml()
        cha_origins()
        cha()


def _report_qualification(results):
    # The required evidence is independent of the list of executed checks.
    require(
        results
        == (
            (b"GO", False, True),
            (b"G", False, False),
            (b"GOGO", False, False),
            (b"", False, False),
            (b"GO", True, False),
            "nowait",
            "duplicate",
            "redaction",
            "ambiguous-close",
            "SIGINT",
            "SIGBREAK",
            "partial",
            "ambiguous",
            "start",
            "unsettled-then-clean",
        )
    )
    print("WINVAULT SYNTHETIC PASSED", flush=True)


# Windows spawn reloads this main file in each interpreter. Set up only
# pywin32's reviewed DLL directory, without executing any site .pth files.
if __name__ in ("__main__", "__mp_main__"):
    try:
        job_id = os.environ["GITHUB_JOB"]
        if __name__ == "__main__" and sys.argv[1:] == []:
            run(job_id)
            print("WINVAULT PASSED", job_id)
        else:
            if __name__ == "__main__":
                require(
                    sys.argv[1:] == ["child"]
                    or (job_id == "winvault" and sys.argv[1:] == ["qualify"])
                )
                _await_launch_grant()
            authorize(job_id)
            sys.addaudithook(deny_network)
            if job_id == "winvault-cha":
                dll_dir = getattr(os, "add_dll_directory")(
                    str(Path.cwd().parent / "lib/pywin32_system32")
                )
            if __name__ == "__main__":
                if sys.argv[1:] == ["qualify"]:
                    import atexit
                    import multiprocessing.util

                    atexit.unregister(multiprocessing.util._exit_function)
                    multiprocessing.util._exiting = True
                    sys.path.append(str(Path.cwd()))
                    from tests.update.winvault_qualification import qualify

                    _report_qualification(qualify())
                else:
                    child_main(job_id)
    except BaseException:
        print("WINVAULT FAILED")
        raise SystemExit(1) from None
