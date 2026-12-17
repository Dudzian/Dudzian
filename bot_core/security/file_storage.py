"""Magazyn sekretów oparty o zaszyfrowany plik dla środowisk headless."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Dict

from bot_core.security.base import SecretStorage, SecretStorageError

MAX_SECRET_BACKUP_BYTES = 1024 * 1024
MAX_PBKDF2_ITERATIONS = 1_000_000
_BACKUP_READ_CHUNK_BYTES = 64 * 1024
_DEFAULT_PBKDF2_ITERATIONS = 390_000

try:  # pragma: no cover - zależne od środowiska CI
    from cryptography.fernet import Fernet, InvalidToken
except ImportError as exc:  # pragma: no cover - import zależy od opcjonalnej zależności
    _FERNET_IMPORT_ERROR: Exception | None = exc
    Fernet = None  # type: ignore[assignment]
    InvalidToken = Exception  # type: ignore[assignment]
else:
    _FERNET_IMPORT_ERROR = None


def _check_backup_size(size: int) -> None:
    if size > MAX_SECRET_BACKUP_BYTES:
        raise SecretStorageError(
            f"Kopia zapasowa magazynu sekretów przekracza limit {MAX_SECRET_BACKUP_BYTES} bajtów."
        )


def read_secret_backup(path: Path) -> bytes:
    """Read a backup up to the recovery limit, plus one byte to detect overflow."""

    data = bytearray()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(
            min(_BACKUP_READ_CHUNK_BYTES, MAX_SECRET_BACKUP_BYTES + 1 - len(data))
        ):
            data.extend(chunk)
            _check_backup_size(len(data))
    return bytes(data)


def validate_pbkdf2_iterations(iterations: object) -> int:
    """Enforce the cost bound for an integer PBKDF2 work factor."""

    if type(iterations) is not int or not 1 <= iterations <= MAX_PBKDF2_ITERATIONS:
        raise SecretStorageError(
            f"Liczba iteracji PBKDF2 musi być liczbą całkowitą od 1 do {MAX_PBKDF2_ITERATIONS}."
        )
    return iterations


def _stored_iterations(value: object, default: int) -> int:
    # Legacy documents can omit the field, use null or contain decimal text.
    if value is None:
        value = default
    elif isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise SecretStorageError("Pole 'iterations' PBKDF2 jest niepoprawne.") from None
    return validate_pbkdf2_iterations(value)


def _derive_key(
    passphrase: str, salt: bytes, *, iterations: int = _DEFAULT_PBKDF2_ITERATIONS
) -> bytes:
    """Wyprowadza klucz symetryczny z hasła użytkownika."""

    key = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, iterations, dklen=32)
    return base64.urlsafe_b64encode(key)


class EncryptedFileSecretStorage(SecretStorage):
    """Przechowuje sekrety w pliku zaszyfrowanym kluczem pochodnym od hasła."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        passphrase: str,
        *,
        iterations: int = _DEFAULT_PBKDF2_ITERATIONS,
    ) -> None:
        if _FERNET_IMPORT_ERROR is not None:
            raise SecretStorageError(
                "Biblioteka 'cryptography' jest wymagana do korzystania z szyfrowanego magazynu "
                "plikowego. Zainstaluj ją poleceniem 'pip install cryptography'."
            ) from _FERNET_IMPORT_ERROR

        self._path = Path(path).expanduser().resolve()
        self._passphrase = passphrase
        self._iterations = iterations
        self._data: Dict[str, str] = {}
        self._salt: bytes | None = None
        self._fernet: Fernet | None = None

        self._load_or_initialize()

    # ------------------------------------------------------------------
    # Implementacja interfejsu ``SecretStorage``
    # ------------------------------------------------------------------
    def get_secret(self, key: str) -> str | None:
        return self._data.get(key)

    def set_secret(self, key: str, value: str) -> None:
        self._data[key] = value
        self._persist()

    def delete_secret(self, key: str) -> None:
        if key in self._data:
            del self._data[key]
            self._persist()

    # ------------------------------------------------------------------
    # Metody pomocnicze
    # ------------------------------------------------------------------
    @property
    def iterations(self) -> int:
        return self._iterations

    def export_backup(self) -> str:
        payload = self._build_payload()
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        backup = base64.b64encode(encoded.encode("utf-8"))
        _check_backup_size(len(backup))
        return backup.decode("ascii")

    @classmethod
    def recover_from_backup(
        cls,
        path: str | os.PathLike[str],
        passphrase: str,
        backup: str | bytes,
    ) -> "EncryptedFileSecretStorage":
        # Each UTF-8 code point occupies at least one byte. Check the length
        # before allocating a UTF-8 buffer for a programmatic str input.
        _check_backup_size(len(backup))
        try:
            if isinstance(backup, str):
                _check_backup_size(len(backup.encode("utf-8")))
                raw = backup.strip()
            else:
                raw = backup.decode("utf-8").strip()
        except UnicodeError:
            raise SecretStorageError(
                "Kopia zapasowa magazynu sekretów wymaga kodowania UTF-8."
            ) from None

        try:
            if raw.startswith("{"):
                payload = json.loads(raw)
            else:
                try:
                    decoded = base64.b64decode(raw)
                except (ValueError, binascii.Error):
                    decoded = raw.encode("utf-8")
                payload = json.loads(decoded.decode("utf-8"))
        except (ValueError, RecursionError):
            raise SecretStorageError(
                "Nie udało się zdekodować zapasowego magazynu sekretów."
            ) from None
        if not isinstance(payload, dict):
            raise SecretStorageError("Backup magazynu sekretów musi być obiektem JSON.")
        _stored_iterations(payload.get("iterations"), _DEFAULT_PBKDF2_ITERATIONS)

        # Keep the final component unresolved: replacement must never follow a
        # caller-supplied symlink to another file.
        target = Path(path).expanduser().absolute()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise SecretStorageError("Docelowy magazyn sekretów nie może być dowiązaniem.")

        # Authenticate in a private directory on the target filesystem. A failed
        # password, malformed document or failed replacement leaves the existing
        # vault untouched and removes the candidate automatically.
        with TemporaryDirectory(prefix=".secret-recovery-", dir=target.parent) as staging:
            with NamedTemporaryFile("w", dir=staging, delete=False, encoding="utf-8") as candidate:
                try:
                    json.dump(payload, candidate, ensure_ascii=False, separators=(",", ":"))
                except (UnicodeError, RecursionError):
                    raise SecretStorageError(
                        "Kopia zapasowa magazynu sekretów jest niepoprawna."
                    ) from None
                candidate.flush()
                os.fsync(candidate.fileno())
            try:
                restored = cls(candidate.name, passphrase)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise SecretStorageError(
                    "Kopia zapasowa magazynu sekretów jest niepoprawna."
                ) from exc
            os.replace(candidate.name, target)
            restored._path = target
            return restored

    def rotate_passphrase(self, new_passphrase: str, *, iterations: int | None = None) -> None:
        if iterations is not None:
            self._iterations = validate_pbkdf2_iterations(iterations)
        self._passphrase = new_passphrase
        self._salt = os.urandom(16)
        key = _derive_key(self._passphrase, self._salt, iterations=self._iterations)
        self._fernet = Fernet(key)
        self._persist()

    def _ensure_crypto(self) -> Fernet:
        if self._fernet is None or self._salt is None:
            raise SecretStorageError("Magazyn plikowy nie został poprawnie zainicjalizowany.")
        return self._fernet

    def _load_or_initialize(self) -> None:
        if not self._path.exists():
            self._iterations = validate_pbkdf2_iterations(self._iterations)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._salt = os.urandom(16)
            key = _derive_key(self._passphrase, self._salt, iterations=self._iterations)
            self._fernet = Fernet(key)
            self._data = {}
            self._persist()
            return

        with self._path.open("r", encoding="utf-8") as handle:
            try:
                payload = json.load(handle)
            except (ValueError, RecursionError):
                raise SecretStorageError(
                    "Plik magazynu sekretów jest uszkodzony. Usuń go ręcznie i zapisz sekrety ponownie."
                ) from None

        if not isinstance(payload, dict) or "salt" not in payload or "ciphertext" not in payload:
            raise SecretStorageError(
                "Plik magazynu sekretów ma niepoprawną strukturę. Usuń go i zainicjalizuj ponownie."
            )
        self._iterations = _stored_iterations(payload.get("iterations"), self._iterations)

        try:
            self._salt = base64.b64decode(payload["salt"])
            ciphertext = base64.b64decode(payload["ciphertext"])
        except (TypeError, ValueError):
            raise SecretStorageError(
                "Nie udało się odczytać danych z pliku magazynu sekretów."
            ) from None

        key = _derive_key(self._passphrase, self._salt, iterations=self._iterations)
        self._fernet = Fernet(key)

        try:
            decrypted = self._fernet.decrypt(ciphertext)
        except InvalidToken as exc:
            raise SecretStorageError(
                "Nieprawidłowe hasło lub uszkodzone dane magazynu sekretów."
            ) from exc

        try:
            raw_dict = json.loads(decrypted.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SecretStorageError(
                "Nie udało się zdeserializować danych z magazynu sekretów."
            ) from exc

        if not isinstance(raw_dict, dict):
            raise SecretStorageError(
                "Oczekiwano słownika z parami klucz/wartość w magazynie sekretów."
            )

        self._data = {str(k): str(v) for k, v in raw_dict.items()}

    def _build_payload(self) -> dict[str, object]:
        salt = self._salt
        if salt is None:
            raise SecretStorageError("Brak soli kryptograficznej w magazynie sekretów.")

        fernet = self._ensure_crypto()
        plaintext = json.dumps(self._data, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ciphertext = fernet.encrypt(plaintext)
        checksum = base64.b64encode(hashlib.sha256(ciphertext).digest()).decode("ascii")
        payload: dict[str, object] = {
            "version": 1,
            "salt": base64.b64encode(salt).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
            "iterations": self._iterations,
            "checksum": checksum,
            "updated_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
        }
        return payload

    def _persist(self) -> None:
        payload = self._build_payload()

        with NamedTemporaryFile(
            "w", dir=str(self._path.parent), delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(payload, tmp, separators=(",", ":"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, self._path)
        try:
            os.chmod(self._path, 0o600)
        except PermissionError:  # pragma: no cover - na niektórych systemach (np. Windows)
            pass


__all__ = [
    "EncryptedFileSecretStorage",
    "MAX_PBKDF2_ITERATIONS",
    "MAX_SECRET_BACKUP_BYTES",
    "read_secret_backup",
    "validate_pbkdf2_iterations",
]
