"""
Security middleware: API key authentication + per-IP sliding-window rate limiting.
Dev mode: if no TITANS_API_KEYS env var is set, auth is bypassed.
"""
import os
import time
import threading
from collections import deque
from typing import Deque

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# ── API key config ─────────────────────────────────────────────────────────────
_raw_keys = os.getenv("TITANS_API_KEYS", "")
VALID_KEYS: set[str] = set(k.strip() for k in _raw_keys.split(",") if k.strip())
DEV_MODE = len(VALID_KEYS) == 0

# ── Rate limiter config ────────────────────────────────────────────────────────
RATE_LIMIT = int(os.getenv("RATE_LIMIT_CALLS", "20"))
RATE_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW_SECS", "60"))
_windows: dict[str, Deque[float]] = {}
_rlock = threading.Lock()

EXEMPT_PATHS = {"/health", "/metrics", "/docs", "/openapi.json"}


class AuthRateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        # ── API key check ──────────────────────────────────────────────────────
        if not DEV_MODE:
            key = request.headers.get("X-API-Key", "")
            if key not in VALID_KEYS:
                raise HTTPException(status_code=401, detail="Invalid or missing API key")

        # ── Rate limiting (sliding window per IP) ──────────────────────────────
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()

        with _rlock:
            window: Deque[float] = _windows.setdefault(ip, deque())
            # Evict timestamps outside the window
            while window and now - window[0] > RATE_WINDOW:
                window.popleft()

            if len(window) >= RATE_LIMIT:
                retry_after = int(RATE_WINDOW - (now - window[0])) + 1
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            window.append(now)

        return await call_next(request)
