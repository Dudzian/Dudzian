"""Admission and cooperative cancellation for one startup attempt."""

from __future__ import annotations

from enum import Enum, auto
from threading import Event, Lock
from typing import Callable, Generic, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class StartupCancelled(Exception):
    """The operation did not enter its external call."""


class _Phase(Enum):
    ADMITTED = auto()
    STARTED = auto()
    FINISHED = auto()


class StartupOperation(Generic[P, T]):
    def __init__(self, gate: StartupGate, call: Callable[P, T]) -> None:
        self._gate = gate
        self._call = call
        self._state = _Phase.ADMITTED

    def run(self, *args: P.args, **kwargs: P.kwargs) -> T:
        with self._gate._lock:
            self._gate.check()
            if self._state is not _Phase.ADMITTED:
                raise RuntimeError("Startup operation already used")
            self._state = _Phase.STARTED
        try:
            # This is the start boundary. An external call that crosses it
            # owns its outcome and may finish after cancellation is accepted.
            return self._call(*args, **kwargs)
        finally:
            with self._gate._lock:
                self._state = _Phase.FINISHED


class StartupGate:
    def __init__(self) -> None:
        self._lock = Lock()
        self._cancelled = Event()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        if self.is_cancelled():
            raise StartupCancelled

    def run(self, call: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        # Pass an already resolved callable. Attribute lookup may execute
        # external code and must happen before admission.
        with self._lock:
            self.check()
            operation = StartupOperation(self, call)
        return operation.run(*args, **kwargs)
