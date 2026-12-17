"""Bounded checks of synthetic objects on a disposable Windows runner."""

from __future__ import annotations

import hmac
import importlib
import io
import logging
import multiprocessing
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout

from bot_core import windows_custody_filesystem as fs
from core.update import trusted_key
from core.update.trusted_key import TrustedUpdateKeyError, read_trusted_hmac_key
from tests.update.protected_fixture import write_test_key


def _require(condition) -> None:
    if not condition:
        raise ValueError("Incomplete probe evidence")


def _frames(error):
    trace = error.__traceback__
    while trace:
        yield trace.tb_frame
        trace = trace.tb_next


def _acl_evidence(error):
    # Only an explicit rejection at the terminal production frame is evidence.
    # A failed GetAce may still leave locals from the preceding iteration.
    frames = list(_frames(error))
    caller, terminal = frames[-2:]
    _require(caller.f_code is fs._qualify.__code__)
    _require(terminal.f_code is fs._qualify_acl.__code__)
    _require(type(error) is fs.LocalSigningCustodyError)
    outer, data = caller.f_locals, terminal.f_locals
    directory, custody = outer["directory"], outer["custody"]
    _require(type(directory) is bool and type(custody) is bool and data["custody"] is custody)
    _require(outer["handle"] is data["handle"] and outer["trusted"] is data["trusted"])
    kind = "FILE" if not directory else "PARENT" if custody else "ANCESTOR"
    owner, dacl = data["owner"], data["dacl"]
    security = data["security"]
    if error.args == ("custody NTFS owner or DACL is unsafe",):
        if owner is None:
            reason = "NO_OWNER"
        elif security.ConvertSidToStringSid(owner) not in data["trusted"]:
            reason = "OWNER"
        else:
            _require(dacl is None)
            reason = "NULL_DACL"
    else:
        ace = data["ace"]
        tag, flags = ace[0]
        _require((tag, flags) == (data["kind"], data["flags"]))
        _require(not flags & 8 and tag not in (1, 6))
        _require(dacl.GetAce(data["index"]) == ace)
        origin = "INHERITED" if flags & 16 else "EXPLICIT"
        if error.args == ("custody NTFS DACL has an unsupported ACE",):
            _require(tag not in (0, 5))
            reason = origin + "_UNSUPPORTED"
        else:
            _require(error.args == ("custody NTFS DACL permits untrusted modification",))
            _require(tag in (0, 5) and ace[1] & data["forbidden"])
            _require(security.ConvertSidToStringSid(ace[-1]) not in data["trusted"])
            reason = origin + "_MUTATION"
    return "NTFS_ACL_" + kind + "_" + reason, outer["path"]


def acl_code(error: BaseException) -> str:
    try:
        return str(_acl_evidence(error)[0])
    except Exception:
        return "NTFS_ACL_UNKNOWN_QUERY"


def _identity(root):
    path = Path(root)
    _require(path.is_absolute())
    resolved = path.resolve(strict=True)
    info = path.stat()
    _require(stat.S_ISDIR(info.st_mode) and info.st_ino and info.st_dev)
    _require(os.path.samestat(info, resolved.stat()))
    return (info.st_dev, info.st_ino), resolved


def _relation(first, second):
    if not first or not second:
        return "ROOT_UNAVAILABLE"
    try:
        left, right = _identity(first), _identity(second)
        if left[0] == right[0]:
            return "SAME_ROOT"
        for root, other in ((left, right), (right, left)):
            for parent in root[1].parents:
                if _identity(parent)[0] == other[0]:
                    return "ROOT_IDENTITY_UNRESOLVED"
        # Do not qualify redirected or unstable hierarchies as independent bases.
        for base in (Path(first), Path(second)):
            for part in (base, *base.parents):
                info = part.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    return "ROOT_IDENTITY_UNRESOLVED"
        return "DISTINCT_ROOTS"
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return "ROOT_UNAVAILABLE"
    except Exception:
        return "ROOT_IDENTITY_UNRESOLVED"


def _failure(error):
    # No paths, SIDs, credentials, exception messages or arbitrary error codes.
    stage = "UNCLASSIFIED"
    stages = {
        fs._qualify.__code__: "OBJECT_IDENTITY",
        fs._qualify_volume.__code__: "VOLUME",
        fs._qualify_acl.__code__: "ACL_QUERY",
        fs.pinned_directory.__wrapped__.__code__: "PIN_DIRECTORY",
        trusted_key._windows_key_descriptor.__wrapped__.__code__: "KEY_HANDLE",
        read_trusted_hmac_key.__code__: "KEY_READER",
    }
    for _ in range(5):
        if error is None:
            break
        if type(error) is fs.LocalSigningCustodyError:
            code = acl_code(error)
            if code != "NTFS_ACL_UNKNOWN_QUERY":
                return code
        for frame in _frames(error):
            stage = stages.get(frame.f_code, stage)
        number = getattr(error, "winerror", None)
        if type(number) is int:
            return (
                stage
                + "_"
                + {
                    2: "MISSING",
                    5: "ACCESS_DENIED",
                    32: "SHARING",
                    1307: "INVALID_OWNER",
                    1314: "PRIVILEGE",
                    1168: "NOT_FOUND",
                }.get(number, "SYSTEM")
            )
        if isinstance(error, OSError):
            return stage + "_OS_ERROR"
        error = error.__cause__ or error.__context__
    return stage


def _probe(root: str | None) -> str:
    if not root:
        return "DIAGNOSTIC_INCOMPLETE"
    with tempfile.TemporaryDirectory(dir=root) as folder:
        path = write_test_key(Path(folder) / "key", b"utf8:synthetic")
        try:
            _require(read_trusted_hmac_key(path) == b"synthetic")
        except TrustedUpdateKeyError as error:
            code = acl_code(error.__context__ or error)
            if code == "NTFS_ACL_UNKNOWN_QUERY":
                print("KEY_READ", _failure(error), flush=True)
                return "UNKNOWN"
            print(code, flush=True)
            return "UNEXPECTED_DENIAL"
        return "READ_OK"


def _compare():
    runner = os.environ.get("RUNNER_TEMP")
    try:
        account = tempfile.gettempdir()
    except Exception:
        account = None
    roots = runner, account
    try:
        before = [_identity(root) for root in roots]
    except Exception:
        before = []
    relation = _relation(*roots)
    results = []
    for label, root in zip(("RUNNER_TEMP", "ACCOUNT_TEMP"), roots):
        try:
            status = _probe(root)
            if status not in ("READ_OK", "UNEXPECTED_DENIAL", "DIAGNOSTIC_INCOMPLETE", "UNKNOWN"):
                status = "UNKNOWN"
        except Exception as exc:
            print("ROOT_FIXTURE_OR_CLEANUP", _failure(exc), flush=True)
            status = "DIAGNOSTIC_INCOMPLETE"
        results.append(status)
        print(label, status, flush=True)
    if relation == "DISTINCT_ROOTS":
        try:
            _require(
                before == [_identity(root) for root in roots] and _relation(*roots) == relation
            )
        except Exception:
            relation = "ROOT_IDENTITY_UNRESOLVED"
    print(relation, flush=True)
    return relation == "DISTINCT_ROOTS" and results == ["READ_OK", "READ_OK"]


def _denial(error, path, kind):
    cause = error.__context__ or error
    frames = list(_frames(cause))
    last = frames[-1]
    data = last.f_locals
    if kind in ("missing", "read"):
        _require(last.f_code is trusted_key._windows_key_descriptor.__wrapped__.__code__)
        _require(data["path"] == path)
        if kind == "missing":
            _require(getattr(cause, "winerror", None) == 2 and "handle" not in data)
        else:
            _require(cause is error and error.args == ("DACL pliku klucza udostępnia jego treść",))
            ace = data["ace"]
            _require(ace == data["dacl"].GetAce(data["index"]))
            _require(ace[0] == (0, 0) and ace[1] == 1)
            _require(data["security"].ConvertSidToStringSid(ace[-1]) == "S-1-0-0")
    elif kind in ("junction", "hardlink"):
        _require(last.f_code is fs._qualify.__code__ and type(cause) is fs.LocalSigningCustodyError)
        _require(cause.args == ("custody opened object is redirected or unsafe",))
        info = data["info"]
        if kind == "junction":
            _require(data["directory"] and data["path"] == path.parent and info[0] & 0x400)
        else:
            _require(not data["directory"] and data["path"] == path)
            _require(not info[0] & 0x410 and info[7] == 2)
    else:
        code, actual = _acl_evidence(cause)
        expected = {
            "file": path,
            "parent": path.parent,
            "ancestor": path.parent.parent,
            "owner": path,
        }
        _require(actual == expected[kind])
        if kind == "owner":
            _require(code == "NTFS_ACL_FILE_OWNER")
        else:
            _require(code == "NTFS_ACL_" + kind.upper() + "_EXPLICIT_MUTATION")
            ace = data["ace"]
            _require(ace[1] == 2 and data["security"].ConvertSidToStringSid(ace[-1]) == "S-1-0-0")


def _require_denial(path: Path, kind: str) -> str:
    try:
        read_trusted_hmac_key(path)
    except TrustedUpdateKeyError as error:
        _denial(error, path, kind)
        return "EXPECTED_DENIAL_CONFIRMED"
    raise AssertionError("Unsafe synthetic key accepted")


def _negative(root, kind, security, progress):
    progress[0] = "FIXTURE"
    path = write_test_key(root / "key", b"utf8:synthetic")
    progress[0] = "BASELINE_READ"
    _require(read_trusted_hmac_key(path) == b"synthetic" and path.stat().st_nlink == 1)
    target = {"ancestor": root, "parent": path.parent}.get(kind, path)
    alias = root / "alias"
    probe = path

    def descriptor():
        return security.GetNamedSecurityInfo(str(target), security.SE_FILE_OBJECT, 5)

    def state():
        if kind == "missing":
            try:
                path.lstat()
            except FileNotFoundError:
                return None
            raise ValueError("File still present")
        if kind == "hardlink":
            _require(alias.samefile(path) and path.stat().st_nlink == 2)
        elif kind == "junction":
            _require(alias.lstat().st_file_attributes & 0x400 and alias.samefile(path.parent))
        _require(path.read_bytes() == b"utf8:synthetic")
        info = descriptor()
        acl = info.GetSecurityDescriptorDacl()
        return (
            _identity(path.parent),
            path.stat().st_ino,
            info.GetSecurityDescriptorOwner(),
            tuple(acl.GetAce(i) for i in range(acl.GetAceCount())),
        )

    progress[0] = "MUTATION"
    if kind == "hardlink":
        os.link(path, alias)
    elif kind == "missing":
        path.unlink()
    elif kind == "junction":
        importlib.import_module("_winapi").CreateJunction(str(path.parent), str(alias))
        probe = alias / path.name
    else:
        sid = security.CreateWellKnownSid(security.WinNullSid, None)
        if kind == "owner":
            # Never enable restore privileges or change an inherited object.
            security.SetNamedSecurityInfo(
                str(path),
                security.SE_FILE_OBJECT,
                security.OWNER_SECURITY_INFORMATION,
                sid,
                None,
                None,
                None,
            )
            _require(descriptor().GetSecurityDescriptorOwner() == sid)
        else:
            acl = descriptor().GetSecurityDescriptorDacl()
            count = acl.GetAceCount()
            mask = 1 if kind == "read" else 2
            acl.AddAccessAllowedAce(2, mask, sid)
            security.SetNamedSecurityInfo(
                str(target),
                security.SE_FILE_OBJECT,
                security.PROTECTED_DACL_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION,
                None,
                None,
                acl,
                None,
            )
            actual = descriptor().GetSecurityDescriptorDacl()
            _require(actual.GetAceCount() == count + 1)
            _require(any(actual.GetAce(i) == ((0, 0), mask, sid) for i in range(count + 1)))
    progress[0] = "FIXTURE_STATE"
    before = state()
    progress[0] = "DENIAL"
    result = _require_denial(probe, kind)
    progress[0] = "STABILITY"
    _require(before == state())
    return result


def _refuse_unsafe_key() -> None:
    security = importlib.import_module("win32security")
    failed = False
    for kind in ("file", "parent", "ancestor", "owner", "hardlink", "junction", "missing", "read"):
        progress = ["TEMP"]
        try:
            with tempfile.TemporaryDirectory() as folder:
                result = _negative(Path(folder), kind, security, progress)
                progress[0] = "CLEANUP"
            _require(result == "EXPECTED_DENIAL_CONFIRMED")
        except Exception as exc:
            print(kind, progress[0], _failure(exc), flush=True)
            failed = True
            result = "DIAGNOSTIC_INCOMPLETE"
        print(kind, result, flush=True)
    _require(not failed)


def _witness(value, key):
    _require(isinstance(value, str) and len(value) == 64)
    _require(len(key) == 32)
    return hmac.digest(key, b"vault-probe-v1\0" + value.encode(), "sha256")


def _owned_cleanup(native, service, expected, key, observed=None, progress=None):
    # WinVaultKeyring.delete_password also visits the compound name. The probe
    # never creates that second entry, so never issue a delete against it.
    raw = native._read_credential(service)
    if raw is not None:
        _require(raw["UserName"] == "owner")
        value = raw.value
        _require(hmac.compare_digest(_witness(value, key), expected))
        if observed is not None:
            observed.append(value)
        if progress is not None:
            progress[0] = "DELETE"
        native._delete_password(service)
    if progress is not None:
        progress[0] = "VERIFY_ABSENCE"
    _require(native._read_credential(service) is None)
    _require(native._read_credential("owner@" + service) is None)
    _require(native._read_credential("other@" + service) is None)


def _worker(service: str, action: str, expected: bytes, connection, key: bytes) -> None:
    phase = "BACKEND"
    log = io.StringIO()
    values: list[str] = []
    failed = False
    try:
        logging.basicConfig(stream=log, force=True, level=logging.DEBUG)
        with redirect_stdout(log), redirect_stderr(log):
            from bot_core.security.license_keyring import read_existing_password

            keyring = importlib.import_module("keyring")
            native = importlib.import_module("keyring.backends.Windows").WinVaultKeyring()
            native.persist = "session"
            keyring.set_keyring(native)
            phase = "CHECK_EMPTY"
            if action == "empty":
                for prefix in ("", "owner@", "other@"):
                    _require(native._read_credential(prefix + service) is None)
                phase = "EMPTY_IPC"
                connection.send_bytes(expected)
            elif action == "cleanup":
                cleanup = ["OWNERSHIP"]
                try:
                    _owned_cleanup(native, service, expected, key, values, cleanup)
                finally:
                    phase = cleanup[0]
                phase = "CLEANUP_IPC"
                connection.send_bytes(expected)
            else:
                _require(action in ("write", "read", "restart"))
                if action == "write":
                    _require(read_existing_password(service, "owner") is None)
                    for prefix in ("", "owner@", "other@"):
                        _require(native._read_credential(prefix + service) is None)
                    original = secrets.token_hex(32)
                    values.append(original)
                    expected = _witness(original, key)
                    phase = "DEPOSIT_IPC"
                    # Deposit only a cleanup witness before any write. The
                    # parent requires an independent zero exit for success.
                    connection.send_bytes(expected)
                    phase = "CREATE"
                    native.set_password(service, "owner", original)
                phase = "READ"
                value = read_existing_password(service, "owner")
                if isinstance(value, str) and value:
                    values.append(value)
                _require(hmac.compare_digest(_witness(value, key), expected))
                if action == "write":
                    _require(value == original)
                phase = "OTHER_USER"
                _require(read_existing_password(service, "other") is None)
                phase = "DISABLED"
                disabled = importlib.import_module("keyring.backends.fail").Keyring()
                keyring.set_keyring(disabled)
                _require(read_existing_password(service, "owner") is None)
                if action != "write":
                    phase = "REPLY_IPC"
                    connection.send_bytes(expected)
    except BaseException:
        failed = True
    finally:
        try:
            if not failed:
                phase = "REDACTION"
            for secret in values:
                _require(secret not in log.getvalue())
                _require(all(secret not in item for item in (*sys.argv, *os.environ.values())))
        except BaseException:
            failed = True
        connection.close()
    if failed:
        print("VAULT_WORKER", phase, flush=True)
        raise SystemExit(1)


def _finish(proc):
    try:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        _require(not proc.is_alive())
    finally:
        proc.close()


def _batch(ctx, service, action, witness, count=1):
    _require(action in ("empty", "write", "read", "restart", "cleanup"))
    print("VAULT_BEGIN", action, flush=True)
    jobs = []
    unexpected = False
    deadline = time.monotonic() + 45
    try:
        for _ in range(count):
            reader, writer = ctx.Pipe(duplex=False)
            try:
                proc = ctx.Process(
                    target=_worker, args=(service, action, witness[0], writer, witness[1])
                )
                proc.start()
                jobs.append((proc, reader))
            except BaseException:
                reader.close()
                raise
            finally:
                writer.close()
        for proc, reader in jobs:
            proc.join(max(0, deadline - time.monotonic()))
            print(
                "VAULT_EXIT",
                action,
                "TIMEOUT" if proc.exitcode is None else "ZERO" if proc.exitcode == 0 else "NONZERO",
                flush=True,
            )
            if proc.exitcode != 0:
                unexpected = True
    finally:
        for proc, reader in jobs:
            try:
                _finish(proc)
                print("VAULT_REAPED", action, flush=True)
                _require(reader.poll(1))
                packet = reader.recv_bytes(32)
                _require(len(packet) == 32)
                if action == "write":
                    witness[0] = packet
                else:
                    _require(hmac.compare_digest(packet, witness[0]))
                # All writers have been closed. Anything except EOF is invalid.
                _require(reader.poll(1))
                try:
                    reader.recv_bytes(32)
                except EOFError:
                    print("VAULT_IPC_COMPLETE", action, flush=True)
                else:
                    raise ValueError("Unexpected packet")
            except Exception:
                unexpected = True
            finally:
                try:
                    reader.close()
                except Exception:
                    unexpected = True
        _require(not unexpected)
    print("VAULT_COMPLETE", action, flush=True)


def _vault() -> None:
    ctx = multiprocessing.get_context("spawn")
    service = "CryptoHunter-CI-" + secrets.token_hex(16)
    # Unique, independent MAC key for this spawn group. No value or MAC
    # crosses the log boundary. A valid packet alone never proves success.
    witness = [secrets.token_bytes(32), secrets.token_bytes(32)]
    _batch(ctx, service, "empty", witness)
    try:
        _batch(ctx, service, "write", witness)
        _batch(ctx, service, "read", witness, 2)
        _batch(ctx, service, "restart", witness)
    finally:
        _batch(ctx, service, "cleanup", witness)


def _ntfs():
    comparison = _compare()
    _refuse_unsafe_key()
    _require(comparison)


def _native_ntfs():
    try:
        _ntfs()
    except BaseException:
        raise SystemExit(1) from None


def _bounded_ntfs():
    proc = multiprocessing.get_context("spawn").Process(target=_native_ntfs)
    proc.start()
    try:
        proc.join(45)
        _require(proc.exitcode == 0)
    finally:
        _finish(proc)


def main() -> int:
    if os.name != "nt" or not __debug__:
        return 1
    failed = False
    for name, operation in (("NTFS", _bounded_ntfs), ("WINVAULT", _vault)):
        try:
            operation()
        except Exception:
            failed = True
            print(name, "FAILED")
        else:
            print(name, "PASSED")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
