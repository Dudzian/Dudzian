"""Monotoniczny zegar dla walidacji licencji offline."""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

LOGGER = logging.getLogger(__name__)


class LicenseClockStateError(RuntimeError):
    """Istniejący stan zegara licencji jest niedostępny lub nieprawidłowy."""


class ClockService:
    """Przechowuje monotoniczną datę efektywną dla licencji offline."""

    DEFAULT_STATE_PATH = Path("var/security/license_state.json")

    def __init__(
        self,
        *,
        state_path: str | Path | None = None,
        today_provider: Callable[[], date] | None = None,
    ) -> None:
        self._state_path = Path(state_path) if state_path else self.DEFAULT_STATE_PATH
        self._today = today_provider or date.today

    def effective_today(self, license_id: str | None = None) -> date:
        """Zwraca monotoniczną datę, nie cofając się względem poprzednich uruchomień."""

        today = self._today()
        last_seen = self._load_last_seen(license_id)
        if last_seen and last_seen > today:
            LOGGER.debug("Zachowano monotoniczność daty (last_seen=%s)", last_seen)
            return last_seen
        return today

    def remember(self, license_id: str | None, value: date) -> None:
        """Utrwala datę efektywną dla danej licencji."""

        path = self._state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        document: dict[str, object] = {"last_seen_date": value.isoformat()}
        if license_id:
            document["license_id"] = license_id
        handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                json.dump(document, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def reset(self) -> None:
        """Czyści zapamiętany stan (przydatne w testach)."""

        try:
            self._state_path.unlink()
        except FileNotFoundError:
            return

    def _load_last_seen(self, license_id: str | None) -> date | None:
        path = self._state_path
        try:
            document: object = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            if path.is_symlink():
                raise LicenseClockStateError(
                    "Nie udało się odczytać stanu zegara licencji."
                ) from exc
            return None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LicenseClockStateError("Nie udało się odczytać stanu zegara licencji.") from exc
        if not isinstance(document, dict):
            raise LicenseClockStateError("Nieprawidłowy format stanu zegara licencji.")
        date_str = document.get("last_seen_date")
        stored_license_id = document.get("license_id")
        if not isinstance(date_str, str) or (
            stored_license_id is not None and not isinstance(stored_license_id, str)
        ):
            raise LicenseClockStateError("Nieprawidłowy format stanu zegara licencji.")
        try:
            last_seen = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError as exc:
            raise LicenseClockStateError("Nieprawidłowa data stanu zegara licencji.") from exc
        if license_id and stored_license_id not in (None, license_id):
            return None
        return last_seen


__all__ = ["ClockService", "LicenseClockStateError"]
