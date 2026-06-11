"""
Ray remote actor for Titans++ inference.

Replaces Ray Serve deployment to avoid port conflicts with uvicorn.
FastAPI (port 8000) stays as the HTTP layer; this actor handles GPU execution.

Circuit breaker + exponential-backoff retry are preserved.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import ray
import torch

from app.config import settings
from app.core.modeling import TitansModel
from app.core.orchestration import build_graph, DecodeState
from app.services.circuit_breaker import CircuitBreaker
from common import metrics

_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY = 1.0


@ray.remote(num_gpus=settings.num_gpus)
class TitansActor:
    """
    Ray remote actor — runs on a GPU worker.
    One instance per replica; Ray handles scheduling.
    """

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TitansModel(
            d_model=settings.d_model,
            num_layers=settings.num_layers,
            num_experts=settings.num_experts,
        )
        self.model.to(self.device).eval()
        # Build graph once — closures capture self.model
        self.graph = build_graph(self.model)
        self.breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30.0)

    def generate(self, prompt: str, image_id: str = "", audio_id: str = "") -> dict[str, Any]:
        """Synchronous — called via ray.get() from the async gateway."""
        if self.breaker.is_open():
            raise RuntimeError("Circuit breaker OPEN — GPU worker unavailable, retry later")

        last_exc: Exception | None = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                result = self._forward(prompt)
                self.breaker.record_success()
                return result
            except Exception as exc:
                last_exc = exc
                self.breaker.record_failure()
                if attempt < _RETRY_ATTEMPTS - 1:
                    time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))

        raise RuntimeError(f"All {_RETRY_ATTEMPTS} attempts failed: {last_exc}") from last_exc

    def _forward(self, prompt: str) -> dict[str, Any]:
        with torch.no_grad():
            h_t = torch.randn(1, 8, settings.d_model, device=self.device)

            initial_state: DecodeState = {
                "h_t": h_t,
                "q": torch.zeros(1, settings.d_model, device=self.device),
                "o_ltm": torch.zeros(1, settings.d_model, device=self.device),
                "logits": None,
                "tool_name": "",
                "tool_result": "",
                "lb_loss": 0.0,
                "exec_loss": 0.0,
                "mm_losses": {},
                "said_mean_iters": 0.0,
                "moe_entropy": 0.0,
            }

            final = self.graph.invoke(initial_state)

            self._log_metrics(final)

            return {
                "response": f"[Titans++] prompt={prompt[:80]}",
                "said_mean_iters": final["said_mean_iters"],
                "moe_entropy": final["moe_entropy"],
                "tool_used": final.get("tool_result", ""),
                "ltm_size": len(self.model.ltm.store.keys),
            }

    def _log_metrics(self, state: DecodeState) -> None:
        """Push metrics to MLflow — silent on failure so inference is never blocked."""
        try:
            import mlflow, os
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
            mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "titans-plus-plus"))
            with mlflow.start_run(run_name="decode-step"):
                mlflow.log_metrics({
                    "said_mean_iters": state["said_mean_iters"],
                    "moe_entropy":      state["moe_entropy"],
                    "moe_lb_loss":      state["lb_loss"],
                    "ltm_size":         float(len(self.model.ltm.store.keys)),
                    "exec_loss":        state["exec_loss"],
                })
        except Exception:
            pass
