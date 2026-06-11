"""
Mock Titans++ API server for local development without a GPU.
Starts a FastAPI server that returns fake responses so you can
develop the gateway, middleware, and frontend without loading the real model.

Usage:
    python3 scripts/mock_worker.py
    # then: curl -X POST http://localhost:8000/v1/chat/completions \
    #            -H "Content-Type: application/json" \
    #            -d '{"prompt": "hello"}'
"""
import random
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Titans++ Mock Worker", version="mock")


class ChatRequest(BaseModel):
    prompt: str
    image_id: str = ""
    audio_id: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "env": "LOCAL_MOCK"}


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    return {
        "response":        f"[MOCK] echo: {req.prompt[:60]}",
        "said_mean_iters": round(random.uniform(1.0, 5.0), 2),
        "moe_entropy":     round(random.uniform(0.7, 0.95), 4),
        "tool_used":       "",
        "cached":          False,
    }


if __name__ == "__main__":
    print("▶ Mock worker running at http://localhost:8000 (no GPU, no Ray)")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
