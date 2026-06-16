"""
Ray remote actor for Titans++ inference.

Replaces Ray Serve deployment to avoid port conflicts with uvicorn.
FastAPI (port 8000) stays as the HTTP layer; this actor handles GPU execution.

Circuit breaker + exponential-backoff retry are preserved.
"""
from __future__ import annotations

import os
import time
from typing import Any

import ray
import torch
import torch.nn as nn

from app.config import settings
from app.core.modeling import TitansModel
from app.core.orchestration import build_graph, DecodeState
from app.services.circuit_breaker import CircuitBreaker

_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY = 1.0

# Backbone model — TinyLlama by default, override with BACKBONE_MODEL env var.
# On GPU: swap to DeepSeek-R1-Distill-Llama-8B or any HF causal LM.
_BACKBONE_MODEL_ID = os.getenv(
    "BACKBONE_MODEL",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
)


@ray.remote(num_gpus=settings.num_gpus)
class TitansActor:
    """
    Ray remote actor — runs on a GPU worker (or CPU in dev).
    One instance per replica; Ray handles scheduling.
    """

    def __init__(self) -> None:
        from transformers import AutoTokenizer, AutoModel

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Backbone LLM (TinyLlama / DeepSeek / any HF causal LM) ──────────
        self.tokenizer = AutoTokenizer.from_pretrained(_BACKBONE_MODEL_ID)
        self.backbone = AutoModel.from_pretrained(
            _BACKBONE_MODEL_ID,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()

        backbone_hidden = self.backbone.config.hidden_size  # e.g. 2048 for TinyLlama

        # Project backbone hidden size → Titans d_model if they differ
        self.proj = (
            nn.Linear(backbone_hidden, settings.d_model, bias=False).to(self.device)
            if backbone_hidden != settings.d_model
            else nn.Identity().to(self.device)
        )

        # ── Titans++ model ────────────────────────────────────────────────────
        self.model = TitansModel(
            d_model=settings.d_model,
            num_layers=settings.num_layers,
            num_experts=settings.num_experts,
        )
        self.model.to(self.device).eval()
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
            # ── 1. Backbone: prompt → hidden states ───────────────────────────
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            backbone_out = self.backbone(**inputs)
            # last_hidden_state: (1, seq_len, backbone_hidden)
            last_hidden = backbone_out.last_hidden_state

            # ── 2. Project to Titans d_model, take first 8 tokens as h_t ─────
            h_proj = self.proj(last_hidden)          # (1, seq_len, d_model)
            seq_len = h_proj.size(1)
            pad = max(0, 8 - seq_len)
            if pad > 0:
                h_proj = torch.cat([
                    h_proj,
                    torch.zeros(1, pad, settings.d_model, device=self.device),
                ], dim=1)
            h_t = h_proj[:, :8, :]                  # (1, 8, d_model)

            # ── 3. Titans++ graph ─────────────────────────────────────────────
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

            # ── 4. Decode logits → text via backbone tokenizer ────────────────
            if final.get("logits") is not None:
                token_ids = final["logits"].argmax(dim=-1)
                response_text = self.tokenizer.decode(
                    token_ids.squeeze().tolist(),
                    skip_special_tokens=True,
                ) or f"[Titans++] {prompt[:80]}"
            else:
                response_text = f"[Titans++] {prompt[:80]}"

            return {
                "response": response_text,
                "said_mean_iters": final["said_mean_iters"],
                "moe_entropy": final["moe_entropy"],
                "tool_used": final.get("tool_result", ""),
                "ltm_size": len(self.model.ltm.store.keys),
            }

    def _log_metrics(self, state: DecodeState) -> None:
        """Push metrics to MLflow — silent on failure so inference is never blocked."""
        try:
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
            mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "recurlm"))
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
