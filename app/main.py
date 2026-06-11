"""
Titans++ Enterprise Gateway — FastAPI + Ray Actor
"""
import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

import ray
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.middleware.auth import AuthRateLimitMiddleware
from app.middleware.pii import scrub
from app.adapters import redis_cache
from common import metrics, telemetry

_actor: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _actor

    metrics.start_metrics_server(settings.metrics_port)
    telemetry.init_tracing("titans-plus-plus")

    ray.init(address=settings.ray_address, ignore_reinit_error=True)

    from app.services.ray_serve import TitansActor
    _actor = TitansActor.remote()

    yield

    ray.shutdown()


app = FastAPI(title="Titans++ Enterprise API", version="2.0", lifespan=lifespan)
app.add_middleware(AuthRateLimitMiddleware)


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.env.value}


class ChatRequest(BaseModel):
    prompt: str
    image_id: str = ""
    audio_id: str = ""


class ChatResponse(BaseModel):
    response: str
    said_mean_iters: float = 0.0
    moe_entropy: float = 0.0
    tool_used: str = ""
    cached: bool = False


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat(req: ChatRequest):
    clean_prompt = scrub(req.prompt)

    cached = redis_cache.get(clean_prompt, req.image_id, req.audio_id)
    if cached:
        metrics.REQUEST_TOTAL.labels(status="cache_hit").inc()
        return ChatResponse(**cached, cached=True)

    with telemetry.span("titans.request"):
        t0 = time.perf_counter()
        try:
            # Bug 7 fix: use get_running_loop() + run_in_executor (no ensure_future)
            loop   = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                lambda: ray.get(
                    _actor.generate.remote(clean_prompt, req.image_id, req.audio_id)
                ),
            )
        except Exception as exc:
            metrics.REQUEST_TOTAL.labels(status="error").inc()
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        metrics.REQUEST_LATENCY.observe(time.perf_counter() - t0)
        metrics.REQUEST_TOTAL.labels(status="ok").inc()

    payload = {
        "response":        result.get("response", ""),
        "said_mean_iters": result.get("said_mean_iters", 0.0),
        "moe_entropy":     result.get("moe_entropy", 0.0),
        "tool_used":       result.get("tool_used", ""),
    }
    redis_cache.set(clean_prompt, payload, req.image_id, req.audio_id)
    return ChatResponse(**payload)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=not settings.is_prod)
