"""Synthetic session records only. Native entry requires the isolated job."""

from __future__ import annotations

import hmac
import importlib
import io
import logging
import multiprocessing
import os
import secrets
import sys
import time
from contextlib import redirect_stderr, redirect_stdout


def _require(condition) -> None:
    if not condition:
        raise ValueError("Incomplete probe evidence")


def _authorize() -> None:
    from tests.update.winvault_gate import authorize

    authorize("winvault")


def _witness(value, key):
    _require(isinstance(value, str) and len(value) == 64)
    _require(len(key) == 32)
    return hmac.digest(key, b"vault-probe-v1\0" + value.encode(), "sha256")


def _owned_cleanup(native, service, expected, key, observed=None, progress=None):
    _authorize()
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
    _authorize()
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
    _authorize()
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
