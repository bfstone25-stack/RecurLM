"""Tests for PII scrubber and rate limiter logic."""
import pytest
from app.middleware.pii import scrub


def test_scrub_email():
    assert scrub("Contact user@example.com now") == "Contact [EMAIL] now"


def test_scrub_phone():
    result = scrub("Call 555-867-5309 today")
    assert "[PHONE]" in result


def test_scrub_ssn():
    result = scrub("SSN: 123-45-6789")
    assert "[SSN]" in result


def test_scrub_leaves_clean_text():
    text = "The quick brown fox jumps over the lazy dog."
    assert scrub(text) == text


def test_scrub_multiple_pii():
    text = "Email admin@corp.io or call 800-555-1234"
    result = scrub(text)
    assert "[EMAIL]" in result
    assert "[PHONE]" in result
