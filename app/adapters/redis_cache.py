"""
Redis inference cache.
Key: SHA-256 of (prompt, image_id, audio_id).
Value: JSON-serialised decode output.
TTL: 1 hour by default.
"""
import json
import hashlib
import os
from typing import Any

try:
    import redis

    _client = redis.Redis(
        host=os.getenv("REDIS_HOST", "redis"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        db=0,
        decode_responses=True,
        socket_connect_timeout=2,
    )
    _ENABLED = True
except Exception:
    _client = None  # type: ignore[assignment]
    _ENABLED = False

TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))


def _make_key(prompt: str, image_id: str = "", audio_id: str = "") -> str:
    raw = f"{prompt}|{image_id}|{audio_id}"
    return "titans:" + hashlib.sha256(raw.encode()).hexdigest()


def get(prompt: str, image_id: str = "", audio_id: str = "") -> Any | None:
    if not _ENABLED:
        return None
    try:
        val = _client.get(_make_key(prompt, image_id, audio_id))
        return json.loads(val) if val else None
    except Exception:
        return None


def set(prompt: str, result: Any, image_id: str = "", audio_id: str = "") -> None:
    if not _ENABLED:
        return
    try:
        _client.setex(_make_key(prompt, image_id, audio_id), TTL_SECONDS, json.dumps(result))
    except Exception:
        pass
