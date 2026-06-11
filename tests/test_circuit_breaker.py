"""Tests for the 3-state circuit breaker."""
import time
import pytest
from app.services.circuit_breaker import CircuitBreaker, State


def test_starts_closed():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
    assert cb.state == State.CLOSED
    assert not cb.is_open()


def test_opens_after_threshold():
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
    for _ in range(3):
        cb.record_failure()
    assert cb.state == State.OPEN
    assert cb.is_open()


def test_transitions_to_half_open_after_timeout():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
    cb.record_failure()
    cb.record_failure()
    assert cb.is_open()
    time.sleep(0.1)
    assert cb.state == State.HALF_OPEN
    assert cb.allow_probe()


def test_closes_on_success_after_half_open():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
    cb.record_failure()
    cb.record_failure()
    time.sleep(0.1)
    assert cb.state == State.HALF_OPEN
    cb.record_success()
    assert cb.state == State.CLOSED


def test_reopens_on_failure_in_half_open():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
    cb.record_failure()
    cb.record_failure()
    time.sleep(0.1)
    assert cb.state == State.HALF_OPEN
    cb.record_failure()
    assert cb.state == State.OPEN
