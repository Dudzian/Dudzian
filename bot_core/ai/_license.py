"""Pomocnicze funkcje kontroli dostępu do modułu AI Signals."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bot_core.security.guards import CapabilityGuard, CapabilityGuardInput

_LOGGER = logging.getLogger(__name__)

_AI_SIGNALS_MODULE = "ai_signals"


def resolve_ai_capability_guard(guard: CapabilityGuardInput) -> CapabilityGuard | None:
    from bot_core.security.guards import resolve_capability_guard

    return resolve_capability_guard(guard)


def ensure_ai_signals_enabled(
    feature: str | None = None,
    *,
    capability_guard: CapabilityGuardInput = ...,
) -> None:
    """Wymusza posiadanie modułu AI Signals dla wskazanej funkcji."""

    guard = resolve_ai_capability_guard(capability_guard)
    if guard is None:
        _LOGGER.debug(
            "Funkcja %s działa bez nakładki licencji offline.",
            feature or "funkcji AI",
        )
        return

    if feature:
        message = (
            f"Funkcja '{feature}' wymaga modułu AI Signals. Skontaktuj się z opiekunem licencji."
        )
    else:
        message = "Moduł AI Signals jest wymagany do korzystania z tej funkcji."
    guard.require_module(_AI_SIGNALS_MODULE, message=message)


__all__ = ["ensure_ai_signals_enabled"]
