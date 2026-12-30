"""Obsługa licencji offline podpisanych kluczem Ed25519."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from string import hexdigits
from threading import Lock
from typing import Any, Callable, Iterator, Mapping, MutableMapping, Protocol

from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

from bot_core.security import fingerprint, license_keyring
from bot_core.security.capabilities import LicenseCapabilities, build_capabilities_from_payload
from bot_core.security.clock import ClockService, LicenseClockStateError
from bot_core.security.hwid import HwIdProvider, HwIdProviderError
from bot_core.security.fingerprint import (
    FingerprintError,
    sign_license_payload,
    verify_license_payload_signature,
)


LOGGER = logging.getLogger(__name__)
# Independently created services can share the clock, status, or audit files.
_LICENSE_STATE_LOCK = Lock()
_HISTORY_VERSION = 2
_HISTORY_BINDING = "license-history-v2"
_HISTORY_LAYOUT = "bounds"


@contextlib.contextmanager
def _history_lock(status_path: Path, *, read_only: bool) -> Iterator[None]:
    """Serialize writes and take an existing lock without creating diagnostic files."""
    lock_path = status_path.with_name(f"{status_path.name}.lock")
    if lock_path.is_symlink():
        raise LicenseStateTamperedError("Blokada historii licencji nie może być dowiązaniem.")
    if not read_only:
        status_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = lock_path.open("rb" if read_only else "a+b")
    except FileNotFoundError:
        if not read_only:
            raise
        # Without a lock file, an initial writer may begin concurrently. The
        # authenticated status still has a single atomic replacement boundary.
        yield
        return
    with lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_RLCK if read_only else msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_SH if read_only else fcntl.LOCK_EX)
        yield


class LicenseServiceError(RuntimeError):
    """Błąd ogólny związany z obsługą licencji offline."""


class LicenseSignatureError(LicenseServiceError):
    """Podpis licencji jest nieprawidłowy."""


class LicenseBundleError(LicenseServiceError):
    """Plik licencji ma niepoprawny format."""


class LicenseHardwareMismatchError(LicenseServiceError):
    """Fingerprint urządzenia nie zgadza się z licencją."""


class LicenseStateTamperedError(LicenseServiceError):
    """Nie udało się odczytać lub zweryfikować istniejącego stanu licencji."""


class LicenseRollbackDetectedError(LicenseServiceError):
    """Wykryto próbę wgrania starszej licencji niż ostatnio zaakceptowana."""


@dataclass(slots=True, init=False)
class LicenseSnapshot:
    """Wyliczone możliwości i surowy payload licencji."""

    bundle_path: Path
    payload: Mapping[str, Any]
    payload_bytes: bytes
    payload_sha256: str
    signature_bytes: bytes
    capabilities: LicenseCapabilities
    effective_date: date
    local_hwid: str | None
    requires_hardware_wallet: bool

    def __init__(
        self,
        *,
        bundle_path: Path,
        payload: Mapping[str, Any],
        payload_bytes: bytes,
        signature_bytes: bytes,
        capabilities: LicenseCapabilities,
        effective_date: date,
        local_hwid: str | None,
        payload_sha256: str | None = None,
        requires_hardware_wallet: bool | None = None,
    ) -> None:
        self.bundle_path = bundle_path
        self.payload = payload
        self.payload_bytes = payload_bytes
        self.signature_bytes = signature_bytes
        self.capabilities = capabilities
        self.effective_date = effective_date
        self.local_hwid = local_hwid
        self.requires_hardware_wallet = bool(
            requires_hardware_wallet
            if requires_hardware_wallet is not None
            else capabilities.require_hardware_wallet_for_outgoing
        )
        digest = payload_sha256 or hashlib.sha256(payload_bytes).hexdigest()
        self.payload_sha256 = digest.lower()


@dataclass(slots=True)
class _HistoryBounds:
    license_id: str | None
    hwid: str | None
    sequence: int | None
    issued_at: datetime | None
    effective_date: date


class _LicenseClock(Protocol):
    def effective_today(self, license_id: str | None = None) -> date: ...

    def remember(self, license_id: str | None, value: date) -> None: ...


class LicenseService:
    """Ładuje licencje offline i buduje warstwę capabilities."""

    DEFAULT_STATE_PATH = Path("var/security/license_state.json")
    DEFAULT_STATUS_PATH = Path("var/security/license_status.json")
    DEFAULT_AUDIT_LOG_PATH = Path("logs/security_admin.log")
    PUBLIC_KEY_ENV = "BOT_CORE_LICENSE_PUBLIC_KEY"

    def __init__(
        self,
        *,
        verify_key_hex: str | None = None,
        state_path: str | Path | None = None,
        status_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        today_provider: Callable[[], date] | None = None,
        clock_service: _LicenseClock | None = None,
        hwid_provider: HwIdProvider | None = None,
        binding_secret_path: str | Path | None = None,
    ) -> None:
        if verify_key_hex is None:
            verify_key_hex = os.environ.get(self.PUBLIC_KEY_ENV)
        if not verify_key_hex:
            raise LicenseServiceError(
                "Brak publicznego klucza Ed25519 do weryfikacji licencji (BOT_CORE_LICENSE_PUBLIC_KEY)."
            )
        try:
            self._verify_key = VerifyKey(bytes.fromhex(verify_key_hex))
        except ValueError as exc:  # pragma: no cover - walidacja konfiguracji
            raise LicenseServiceError("Niepoprawny publiczny klucz Ed25519 (hex).") from exc
        if clock_service is not None:
            self._clock = clock_service
        else:
            self._clock = ClockService(
                state_path=state_path or self.DEFAULT_STATE_PATH,
                today_provider=today_provider,
            )
        self._hwid_provider = hwid_provider or HwIdProvider()
        self._status_path = (
            Path(status_path).expanduser() if status_path else self.DEFAULT_STATUS_PATH
        )
        self._audit_log_path = (
            Path(audit_log_path).expanduser() if audit_log_path else self.DEFAULT_AUDIT_LOG_PATH
        )
        self._binding_secret_path = (
            Path(binding_secret_path).expanduser() if binding_secret_path is not None else None
        )

    # --- API publiczne ---------------------------------------------------------
    def load_from_file(
        self,
        path: str | Path,
        *,
        expected_hwid: str | None = None,
        expected_license_id: str | None = None,
        require_license_id: bool = False,
        publish_local_status: bool = True,
        persist: bool = True,
    ) -> LicenseSnapshot:
        """Verify and commit valid history. Diagnostics can request a read-only snapshot."""
        bundle_path = Path(path).expanduser()
        if not bundle_path.exists():
            raise FileNotFoundError(bundle_path)

        bundle = self._read_bundle(bundle_path)
        payload_bytes = bundle["payload_bytes"]
        signature_bytes = bundle["signature_bytes"]

        try:
            self._verify_key.verify(payload_bytes, signature_bytes)
        except (ValueError, BadSignatureError) as exc:
            raise LicenseSignatureError("Niepoprawny podpis licencji.") from exc

        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LicenseBundleError("Payload licencji nie zawiera poprawnego JSON.") from exc
        if not isinstance(payload, Mapping):
            raise LicenseBundleError("Payload licencji musi być obiektem JSON.")

        hwid = str(payload.get("hwid") or "").strip() or None
        local_hwid: str | None = None
        hwid_error: HwIdProviderError | None = None
        try:
            local_hwid = self._hwid_provider.read()
        except HwIdProviderError as exc:
            hwid_error = exc
            log_method = LOGGER.warning if (hwid or expected_hwid) else LOGGER.debug
            log_method("Nie udało się odczytać fingerprintu urządzenia: %s", exc)

        reference_hwid = expected_hwid or local_hwid
        if hwid:
            if reference_hwid is None:
                message = "Nie udało się zweryfikować fingerprintu urządzenia względem licencji."
                raise LicenseHardwareMismatchError(message) from hwid_error
            if reference_hwid != hwid:
                raise LicenseHardwareMismatchError(
                    f"Fingerprint urządzenia ({reference_hwid}) nie pasuje do licencji ({hwid})."
                )

        if not reference_hwid:
            raise LicenseStateTamperedError(
                "Brak fingerprintu do uwierzytelnienia historii licencji."
            ) from hwid_error

        license_id = (
            str(payload.get("license_id") or payload.get("licenseId") or "").strip() or None
        )
        if require_license_id and license_id is None:
            raise LicenseBundleError("Wymagana licencja nie ma poprawnej tożsamości.")
        if expected_license_id is not None and license_id != expected_license_id:
            raise LicenseBundleError(
                "Identyfikator licencji nie zgadza się z konfiguracją klienta."
            )
        status_path = self._canonical_status_path()
        with _LICENSE_STATE_LOCK, _history_lock(status_path, read_only=not persist):
            history, previous_document = self._read_verified_history(
                status_path, legacy_fingerprints=(reference_hwid, local_hwid), read_only=not persist
            )
            previous = [
                state
                for state in history.values()
                if (not state.license_id or not license_id or state.license_id == license_id)
                and (not state.hwid or not hwid or state.hwid == hwid)
            ]
            clock_identity = self._record_key(license_id, hwid)
            try:
                clock_input = (
                    clock_identity
                    if previous_document is not None and "history_version" in previous_document
                    else license_id
                )
                effective_date = self._compute_effective_date(clock_input)
            except LicenseClockStateError as exc:
                raise LicenseStateTamperedError(str(exc)) from exc
            effective_date = max(
                effective_date,
                max((entry.effective_date for entry in previous), default=effective_date),
            )
            try:
                capabilities = build_capabilities_from_payload(
                    payload, effective_date=effective_date
                )
            except ValueError as exc:
                raise LicenseBundleError(str(exc)) from exc

            snapshot = LicenseSnapshot(
                bundle_path=bundle_path,
                payload=payload,
                payload_bytes=payload_bytes,
                signature_bytes=signature_bytes,
                capabilities=capabilities,
                effective_date=effective_date,
                local_hwid=local_hwid,
                requires_hardware_wallet=capabilities.require_hardware_wallet_for_outgoing,
            )

            current = self._parse_monotonic_payload(self._build_monotonic_payload(snapshot))
            if any(self._is_rollback(entry, current) for entry in previous):
                raise LicenseRollbackDetectedError(
                    "Wykryto próbę załadowania starszej wersji licencji (rollback)."
                )
            if persist:
                if capabilities.trial.enabled and not capabilities.is_trial_active(effective_date):
                    raise LicenseBundleError("Licencja offline trial wygasła.")
                self._write_status_snapshot(
                    snapshot,
                    status_path=status_path,
                    history=history,
                    local_projection=None if publish_local_status else previous_document or {},
                )
                # The signed ledger is authoritative. The views can lag the commit.
                try:
                    self._store_effective_date(clock_identity, effective_date)
                except OSError:
                    LOGGER.warning("Nie udało się odświeżyć widoku zegara licencji.", exc_info=True)
                try:
                    self._append_audit_log(snapshot)
                except (OSError, UnicodeError):
                    LOGGER.warning("Nie udało się zapisać audytu licencji.", exc_info=True)

        return snapshot

    # --- obsługa plików --------------------------------------------------------
    def _read_bundle(self, path: Path) -> dict[str, Any]:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LicenseBundleError("Plik licencji zawiera niepoprawny JSON.") from exc
        if not isinstance(document, Mapping):
            raise LicenseBundleError("Plik licencji musi zawierać obiekt JSON.")

        payload_b64 = document.get("payload_b64")
        signature_b64 = document.get("signature_b64")
        if not isinstance(payload_b64, str) or not isinstance(signature_b64, str):
            raise LicenseBundleError("Licencja musi zawierać pola payload_b64 oraz signature_b64.")

        try:
            payload_bytes = base64.b64decode(payload_b64.encode("ascii"))
        except Exception as exc:
            raise LicenseBundleError("Nie można zdekodować payload_b64 (base64).") from exc

        try:
            signature_bytes = base64.b64decode(signature_b64.encode("ascii"))
        except Exception as exc:
            raise LicenseBundleError("Nie można zdekodować signature_b64 (base64).") from exc

        return {
            "payload_bytes": payload_bytes,
            "signature_bytes": signature_bytes,
        }

    # --- monotoniczny zegar ----------------------------------------------------
    def _compute_effective_date(self, license_id: str | None) -> date:
        return self._clock.effective_today(license_id)

    def _store_effective_date(self, license_id: str | None, value: date) -> None:
        self._clock.remember(license_id, value)

    # --- zapisywanie stanu -----------------------------------------------------
    def _canonical_status_path(self) -> Path:
        try:
            if self._status_path.is_symlink() and not self._status_path.exists():
                raise LicenseStateTamperedError("Dowiązanie statusu licencji nie ma celu.")
            return self._status_path.resolve()
        except (OSError, RuntimeError) as exc:
            if isinstance(exc, LicenseStateTamperedError):
                raise
            raise LicenseStateTamperedError("Nie można ustalić ścieżki historii licencji.") from exc

    def _write_status_snapshot(
        self,
        snapshot: LicenseSnapshot,
        *,
        status_path: Path,
        history: Mapping[str, _HistoryBounds],
        local_projection: Mapping[str, object] | None,
    ) -> None:
        document: dict[str, object] = {
            "license_id": snapshot.capabilities.license_id,
            "edition": snapshot.capabilities.edition,
            "environments": sorted(snapshot.capabilities.environments),
            "modules": sorted(
                name for name, enabled in snapshot.capabilities.modules.items() if enabled
            ),
            "runtime": sorted(
                name for name, enabled in snapshot.capabilities.runtime.items() if enabled
            ),
            "strategies": sorted(
                name for name, enabled in snapshot.capabilities.strategies.items() if enabled
            ),
            "exchanges": sorted(
                name for name, enabled in snapshot.capabilities.exchanges.items() if enabled
            ),
            "limits": {
                "max_paper_controllers": snapshot.capabilities.limits.max_paper_controllers,
                "max_live_controllers": snapshot.capabilities.limits.max_live_controllers,
                "max_concurrent_bots": snapshot.capabilities.limits.max_concurrent_bots,
                "max_alert_channels": snapshot.capabilities.limits.max_alert_channels,
            },
            "trial": {
                "enabled": snapshot.capabilities.trial.enabled,
                "expires_at": (
                    snapshot.capabilities.trial.expires_at.isoformat()
                    if snapshot.capabilities.trial.expires_at
                    else None
                ),
                "active": snapshot.capabilities.is_trial_active(snapshot.effective_date),
            },
            "maintenance": {
                "until": (
                    snapshot.capabilities.maintenance_until.isoformat()
                    if snapshot.capabilities.maintenance_until
                    else None
                ),
                "active": snapshot.capabilities.is_maintenance_active(snapshot.effective_date),
            },
            "issued_at": (
                snapshot.capabilities.issued_at.isoformat()
                if snapshot.capabilities.issued_at
                else None
            ),
            "effective_date": snapshot.effective_date.isoformat(),
            "seats": snapshot.capabilities.seats,
            "holder": dict(snapshot.capabilities.holder),
            "metadata": dict(snapshot.capabilities.metadata),
            "local_hwid": snapshot.local_hwid,
            "payload_sha256": snapshot.payload_sha256,
            "bundle_path": str(snapshot.bundle_path),
            "security": {
                "requires_hardware_wallet_for_outgoing": snapshot.requires_hardware_wallet,
            },
        }

        metadata = self._build_monotonic_payload(snapshot)
        current = self._parse_monotonic_payload(metadata)
        identity = self._record_key(current.license_id, current.hwid)
        previous = history.get(identity)
        bounds = dict(history)
        bounds[identity] = (
            current
            if previous is None
            else _HistoryBounds(
                license_id=current.license_id,
                hwid=current.hwid,
                sequence=max(
                    (value for value in (previous.sequence, current.sequence) if value is not None),
                    default=None,
                ),
                issued_at=max(
                    (
                        value
                        for value in (previous.issued_at, current.issued_at)
                        if value is not None
                    ),
                    default=None,
                ),
                effective_date=max(previous.effective_date, current.effective_date),
            )
        )
        if local_projection is not None:
            document = dict(local_projection)
            document.pop("signature", None)
        document.update(
            history_version=_HISTORY_VERSION,
            history_layout=_HISTORY_LAYOUT,
            history={key: self._encode_bounds(value) for key, value in bounds.items()},
            monotonic=metadata,
        )
        try:
            signature = sign_license_payload(
                document,
                fingerprint=_HISTORY_BINDING,
                secret_path=self._binding_secret_path,
            )
        except FingerprintError as exc:
            raise LicenseServiceError("Nie udało się uwierzytelnić historii licencji.") from exc
        document["signature"] = dict(signature)

        payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        tmp_path = status_path.with_suffix(status_path.suffix + ".tmp")
        if tmp_path.is_symlink():
            raise LicenseStateTamperedError("Plik tymczasowy historii nie może być dowiązaniem.")
        try:
            # Remove an uncommitted file left by an interrupted writer under the same lock.
            tmp_path.unlink(missing_ok=True)
            with tmp_path.open("x", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(status_path)
            dir_flags = os.O_RDONLY
            if hasattr(os, "O_DIRECTORY"):
                dir_flags |= os.O_DIRECTORY
            try:
                dir_fd = os.open(str(status_path.parent), dir_flags)
            except OSError:  # pragma: no cover - zależne od platformy i uprawnień
                LOGGER.debug("Nie udało się zsynchronizować katalogu statusu.", exc_info=True)
            else:
                try:
                    os.fsync(dir_fd)
                except OSError:  # pragma: no cover - zależne od systemu plików
                    LOGGER.debug("fsync katalogu statusu zakończone ostrzeżeniem.", exc_info=True)
                finally:
                    os.close(dir_fd)
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()
            raise

    def _build_monotonic_payload(self, snapshot: LicenseSnapshot) -> MutableMapping[str, object]:
        payload: MutableMapping[str, object] = {
            "license_id": snapshot.capabilities.license_id,
            "hwid": snapshot.capabilities.hwid,
            "effective_date": snapshot.effective_date.isoformat(),
            "payload_sha256": snapshot.payload_sha256,
            "recorded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "requires_hardware_wallet_for_outgoing": snapshot.requires_hardware_wallet,
        }

        # Capabilities expose a calendar date. Use the signed field first so
        # the history can also preserve the time and offset when supplied.
        raw = snapshot.payload.get("issued_at") or snapshot.payload.get("issuedAt")
        issued_at = self._parse_iso_datetime(raw)
        if issued_at is None and snapshot.capabilities.issued_at is not None:
            issued_at = self._parse_iso_datetime(snapshot.capabilities.issued_at.isoformat())
        if issued_at is not None:
            payload["issued_at"] = issued_at.isoformat().replace("+00:00", "Z")

        sequence_value = snapshot.payload.get("sequence")
        if sequence_value is None:
            sequence_value = snapshot.payload.get("serial")
        if type(sequence_value) is int:
            payload["sequence"] = sequence_value
        elif isinstance(sequence_value, (str, float)):
            try:
                # Accept historical integer-valued representations only.
                sequence = int(sequence_value)
                if isinstance(sequence_value, str) or sequence == sequence_value:
                    payload["sequence"] = sequence
            except (ValueError, OverflowError):
                pass

        return payload

    def _load_status_document(self, status_path: Path | None = None) -> Mapping[str, object] | None:
        status_path = self._canonical_status_path() if status_path is None else status_path
        try:
            document: object = json.loads(status_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            if status_path.is_symlink():
                raise LicenseStateTamperedError("Nie udało się odczytać statusu licencji.") from exc
            return None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LicenseStateTamperedError("Nie udało się odczytać statusu licencji.") from exc
        if not isinstance(document, dict):
            raise LicenseStateTamperedError("Status licencji musi być obiektem JSON.")
        return document

    @staticmethod
    def _parse_iso_datetime(value: object) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            parsed = datetime.fromisoformat(value.strip())
            if parsed.tzinfo is None:
                # Date-only and zone-less legacy values have UTC semantics.
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            return None

    @staticmethod
    def _parse_iso_date(value: str | None) -> date | None:
        if not value or not isinstance(value, str):
            return None
        try:
            return datetime.fromisoformat(value).date()
        except ValueError:
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
            except ValueError:
                return None

    def _parse_bounds(self, payload: Mapping[str, Any]) -> _HistoryBounds:
        raw_license_id = payload.get("license_id")
        if raw_license_id is not None and not isinstance(raw_license_id, str):
            raise LicenseStateTamperedError("Nieprawidłowy identyfikator w statusie licencji.")
        license_id = (raw_license_id or "").strip() or None
        raw_hwid = payload.get("hwid")
        if raw_hwid is not None and not isinstance(raw_hwid, str):
            raise LicenseStateTamperedError("Nieprawidłowe powiązanie HWID w statusie licencji.")
        hwid = (raw_hwid or "").strip() or None

        sequence_value = payload.get("sequence")
        sequence: int | None = None
        if type(sequence_value) is int:
            sequence = sequence_value
        elif isinstance(sequence_value, str) and sequence_value.strip():
            try:
                sequence = int(sequence_value.strip())
            except ValueError:
                pass
        if "sequence" in payload and sequence is None:
            raise LicenseStateTamperedError("Nieprawidłowa sekwencja w statusie licencji.")

        issued_at = self._parse_iso_datetime(payload.get("issued_at"))
        if "issued_at" in payload and issued_at is None:
            raise LicenseStateTamperedError("Nieprawidłowa data wystawienia w statusie licencji.")
        effective_date = self._parse_iso_date(payload.get("effective_date"))
        if effective_date is None:
            raise LicenseStateTamperedError("Nieprawidłowa data efektywna w statusie licencji.")
        return _HistoryBounds(license_id, hwid, sequence, issued_at, effective_date)

    def _parse_monotonic_payload(self, payload: Mapping[str, object]) -> _HistoryBounds:
        self._validate_record_digest(payload)
        return self._parse_bounds(payload)

    @staticmethod
    def _validate_record_digest(payload: Mapping[str, object]) -> None:
        digest = payload.get("payload_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in hexdigits for character in digest)
        ):
            raise LicenseStateTamperedError("Nieprawidłowy skrót w statusie licencji.")

    @staticmethod
    def _encode_bounds(bounds: _HistoryBounds) -> dict[str, object]:
        record: dict[str, object] = {
            "license_id": bounds.license_id,
            "hwid": bounds.hwid,
            "effective_date": bounds.effective_date.isoformat(),
        }
        if bounds.sequence is not None:
            record["sequence"] = bounds.sequence
        if bounds.issued_at is not None:
            record["issued_at"] = bounds.issued_at.isoformat().replace("+00:00", "Z")
        return record

    @staticmethod
    def _record_key(license_id: str | None, hwid: str | None) -> str:
        return json.dumps([license_id, hwid], ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _is_rollback(previous: _HistoryBounds, current: _HistoryBounds) -> bool:
        if previous.sequence is not None and current.sequence is not None:
            if current.sequence < previous.sequence:
                return True
        if previous.issued_at and current.issued_at:
            if current.issued_at < previous.issued_at:
                return True
        return current.effective_date < previous.effective_date

    def _read_verified_history(
        self,
        status_path: Path,
        *,
        legacy_fingerprints: tuple[str | None, ...],
        read_only: bool = False,
    ) -> tuple[dict[str, _HistoryBounds], Mapping[str, object] | None]:
        document = self._load_status_document(status_path)
        if document is None:
            return {}, None
        monotonic = document.get("monotonic")
        signature = document.get("signature")
        if not isinstance(monotonic, Mapping) or not isinstance(signature, Mapping):
            raise LicenseStateTamperedError("Brak poprawnego podpisanego stanu licencji.")

        if not ({"history_version", "history", "history_layout"} & document.keys()):
            # Migrate only a record authenticated by a fingerprint known to this verifier.
            candidates = tuple(dict.fromkeys(item for item in legacy_fingerprints if item))
            signed_by = self._verify_history_signature(
                monotonic, signature, candidates, read_only=read_only
            )
            state = self._parse_monotonic_payload(monotonic)
            # Legacy display fields were unsigned. Only retain an authenticated local identity.
            projection = (
                {"license_id": state.license_id, "local_hwid": signed_by}
                if signed_by == legacy_fingerprints[-1]
                else {}
            )
            return {self._record_key(state.license_id, state.hwid): state}, projection

        version = document.get("history_version")
        records = document.get("history")
        if type(version) is not int or version != _HISTORY_VERSION or not isinstance(records, dict):
            raise LicenseStateTamperedError("Nierozpoznany format historii licencji.")
        signed = {key: value for key, value in document.items() if key != "signature"}
        self._verify_history_signature(signed, signature, (_HISTORY_BINDING,), read_only=read_only)
        layout = document.get("history_layout")
        if "history_layout" in document and layout != _HISTORY_LAYOUT:
            raise LicenseStateTamperedError("Nierozpoznany układ historii licencji.")
        latest = self._parse_monotonic_payload(monotonic)
        latest_key = self._record_key(latest.license_id, latest.hwid)
        if layout is None and records.get(latest_key) != monotonic:
            raise LicenseStateTamperedError("Niespójny ostatni rekord historii licencji.")
        verified: dict[str, _HistoryBounds] = {}
        for key, record in records.items():
            if not isinstance(key, str) or not isinstance(record, Mapping):
                raise LicenseStateTamperedError("Nieprawidłowy rekord historii licencji.")
            if layout is None:
                self._validate_record_digest(record)
            state = self._parse_bounds(record)
            if key != self._record_key(state.license_id, state.hwid):
                raise LicenseStateTamperedError("Niezgodna tożsamość rekordu historii licencji.")
            verified[key] = state
        bound = verified.get(latest_key)
        if (
            bound is None
            or bound.effective_date < latest.effective_date
            or (
                latest.sequence is not None
                and (bound.sequence is None or bound.sequence < latest.sequence)
            )
            or (
                latest.issued_at is not None
                and (bound.issued_at is None or bound.issued_at < latest.issued_at)
            )
        ):
            raise LicenseStateTamperedError("Niespójne granice ostatniego rekordu historii.")
        return verified, document

    def _read_binding_secret(self) -> bytes:
        """Read the existing verifier key using the usual keyring precedence."""
        try:
            record = license_keyring.read_existing_password(
                fingerprint.LICENSE_SECRET_KEYRING_SERVICE, fingerprint.LICENSE_SECRET_KEYRING_ENTRY
            )
        except UnicodeError as exc:
            raise FingerprintError("Rekord keychaina ma niepoprawne kodowanie.") from exc
        if record is not None:
            return fingerprint._decode_keyring_record(record)

        path: Path = fingerprint._license_secret_path(self._binding_secret_path)
        try:
            document: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FingerprintError("Nie można odczytać istniejącego sekretu licencji.") from exc
        if not isinstance(document, Mapping):
            raise FingerprintError("Zaszyfrowany sekret licencji ma niepoprawną strukturę.")
        secret: bytes = fingerprint._decrypt_license_secret(document)
        return secret

    def _verify_history_signature(
        self,
        payload: Mapping[str, object],
        signature: Mapping[str, object],
        candidates: tuple[str, ...],
        *,
        read_only: bool,
    ) -> str:
        try:
            secret = self._read_binding_secret() if read_only and candidates else None
            authenticated = next(
                (
                    candidate
                    for candidate in candidates
                    if verify_license_payload_signature(
                        payload,
                        signature,
                        fingerprint=candidate,
                        secret=secret,
                        secret_path=self._binding_secret_path,
                    )
                ),
                None,
            )
        except FingerprintError as exc:
            raise LicenseStateTamperedError(
                "Nie udało się zweryfikować podpisu pliku statusu licencji."
            ) from exc
        if authenticated is None:
            raise LicenseStateTamperedError(
                "Podpis pliku statusu licencji jest nieprawidłowy lub sekret został usunięty."
            )
        return authenticated

    def _append_audit_log(self, snapshot: LicenseSnapshot) -> None:
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        local_hwid_hash: str | None = None
        if snapshot.local_hwid:
            digest = hashlib.sha256(snapshot.local_hwid.encode("utf-8")).hexdigest()
            # Skrócenie hash do czytelnej długości – pełna wartość dostępna do korelacji.
            local_hwid_hash = digest[:24]

        previous_activations = 0
        if local_hwid_hash and self._audit_log_path.exists():
            try:
                with self._audit_log_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            LOGGER.warning(
                                "Nie udało się sparsować wpisu audytowego licencji: %s", line
                            )
                            continue
                        if not isinstance(record, Mapping):
                            LOGGER.warning("Wpis audytowy licencji nie jest obiektem JSON.")
                            continue
                        if record.get("local_hwid_hash") == local_hwid_hash:
                            previous_activations += 1
            except (OSError, UnicodeError):
                LOGGER.warning("Nie udało się odczytać logu audytowego licencji.", exc_info=True)
                return

        entry = {
            "timestamp": timestamp,
            "event": "license_snapshot",
            "license_id": snapshot.capabilities.license_id,
            "edition": snapshot.capabilities.edition,
            "trial_active": snapshot.capabilities.is_trial_active(snapshot.effective_date),
            "maintenance_active": snapshot.capabilities.is_maintenance_active(
                snapshot.effective_date
            ),
            "bundle_path": str(snapshot.bundle_path),
            "payload_sha256": snapshot.payload_sha256,
            "local_hwid_hash": local_hwid_hash,
            "activation_count": (previous_activations + 1) if local_hwid_hash else 1,
            "repeat_activation": previous_activations > 0,
            "requires_hardware_wallet": snapshot.requires_hardware_wallet,
        }

        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._audit_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


__all__ = [
    "LicenseBundleError",
    "LicenseHardwareMismatchError",
    "LicenseRollbackDetectedError",
    "LicenseService",
    "LicenseServiceError",
    "LicenseSignatureError",
    "LicenseStateTamperedError",
    "LicenseSnapshot",
]
