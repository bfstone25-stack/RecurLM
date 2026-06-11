"""
3-state circuit breaker for the Ray Serve → GPU worker call path.

States:
  CLOSED    — normal, all calls go through
  OPEN      — tripped; fast-fail for `recovery_timeout` seconds
  HALF_OPEN — one probe call allowed; success → CLOSED, failure → OPEN
"""
import time
import threading
from enum import Enum, auto


class State(Enum):
    CLOSED = auto()
    OPEN = auto()
    HALF_OPEN = auto()


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        name: str = "default",
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout

        self._state = State.CLOSED
        self._failure_count = 0
        self._opened_at: float = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> State:
        with self._lock:
            if self._state == State.OPEN:
                if time.monotonic() - self._opened_at >= self.recovery_timeout:
                    self._state = State.HALF_OPEN
            return self._state

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._state = State.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold or self._state == State.HALF_OPEN:
                self._state = State.OPEN
                self._opened_at = time.monotonic()
                self._failure_count = 0

    def is_open(self) -> bool:
        return self.state == State.OPEN

    def allow_probe(self) -> bool:
        return self.state == State.HALF_OPEN
