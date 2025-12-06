
from __future__ import annotations
import torch
from ray import serve
from app.config import settings
from app.core.modeling import TitansModel

@serve.deployment(
    name="titans_plus_plus",
    ray_actor_options={"num_gpus": settings.num_gpus},
    autoscaling_config={"min_replicas": 1, "max_replicas": 3},
)
class TitansDeployment:
    def __init__(self) -> None:
        print(f"[Serve] Loading model on {settings.num_gpus} GPU(s)...")
        self.model = TitansModel(d_model=1024, num_layers=4)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() and settings.num_gpus > 0 else "cpu")
        self.model.to(self.device)

    async def generate(self, prompt: str) -> str:
        with torch.no_grad():
            h_t = torch.randn(1, 4, 1024, device=self.device)
            _logits, m_bar = self.model.forward_step(h_t)
            depth = float(m_bar.item())
        return f"[Titans++] depth={depth:.0f} | prompt={prompt}"
