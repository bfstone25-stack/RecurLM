
import ray
from ray import serve
from fastapi import FastAPI
from pydantic import BaseModel
from app.config import settings
from app.services.ray_serve import TitansDeployment

app = FastAPI(title="Titans++ Enterprise API", version="1.0")

class ChatRequest(BaseModel):
    prompt: str

@app.on_event("startup")
async def startup_event():
    if not ray.is_initialized():
        ray.init(address=settings.ray_address, ignore_reinit_error=True)
        print(f"[Gateway] Connected to Ray at {settings.ray_address}")
    serve.start(detached=True)
    TitansDeployment.deploy()
    print("[Gateway] Titans++ Model Service deployed.")

@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    handle = serve.get_deployment("titans_plus_plus").get_handle()
    res = await handle.generate.remote(req.prompt)
    return {"response": res}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
