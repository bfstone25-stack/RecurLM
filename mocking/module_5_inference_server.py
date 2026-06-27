
"""
Module 5: Inference Server (Ray Serve sketch with safe fallbacks)

- Tries to import Ray Serve; if unavailable, provides a local class with a similar API.
- Demonstrates how to wrap the FixedPoint layer and LTM client in a service.
"""

from __future__ import annotations

from typing import List, Generator, Any
import sys

import torch
import torch.nn as nn
from torch import Tensor

from module_1_core_layers import FixedPointAttentionLayer, DummyTransformerBlock
from module_2_ltm_client import HybridMemoryClient, InMemoryVectorDB
from module_4_agent_orchestrator import AgentOrchestrator, DummyPolicyHead

# Guarded Ray Serve import
try:
    from ray import serve
    _HAVE_RAY = True
except Exception:
    _HAVE_RAY = False
    class _ServeShim:
        def deployment(*args, **kwargs):
            def deco(cls):
                return cls
            return deco
        def batch(*args, **kwargs):
            def deco(fn):
                return fn
            return deco
    serve = _ServeShim()  # type: ignore


ACTOR_OPTIONS = {"num_gpus": 1}  # demo default
MAX_BATCH_SIZE = 8


@serve.deployment(ray_actor_options=ACTOR_OPTIONS, autoscaling_config={"min_replicas": 1, "max_replicas": 2})
class TitansInferenceServer:
    """Main serving class. In Ray it becomes a deployment; locally it's a plain class."""
    def __init__(self) -> None:
        d_model = 128  # small demo dim

        # Core block T(z) and fixed-point wrapper
        moe_fusion_block = DummyTransformerBlock(d_model=d_model)
        self.layers = nn.ModuleList([
            FixedPointAttentionLayer(moe_fusion_block, m_max=4, epsilon=1e-3, lambda_=0.6)
            for _ in range(3)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, 32000)

        # LTM client with in-memory DB
        vdb = InMemoryVectorDB(dim=d_model)
        self.ltm = HybridMemoryClient(d_model=d_model, db_client=vdb, config={})

        # Agent layer
        action_vocab = ["<NO_TOOL>", "calculator"]
        policy = DummyPolicyHead(d_model=d_model, num_actions=len(action_vocab))
        self.agent = AgentOrchestrator(policy, action_vocab)

    @serve.batch(max_batch_size=MAX_BATCH_SIZE, batch_wait_timeout_s=0.05)
    async def handle_batch(self, requests: List[Any]) -> List[Generator[str, None, None]]:
        bs = len(requests)
        # Demo hidden state
        h_t = torch.randn(bs, 4, self.ln.normalized_shape[0])

        # Return a generator per request
        return [self._streaming_decode_loop(h_t[i:i+1]) for i in range(bs)]

    async def _streaming_decode_loop(self, h_t: Tensor) -> Generator[str, None, None]:
        for _ in range(5):  # stream 5 steps
            z = h_t
            m_bars = []
            for layer in self.layers:
                z, m_bar = layer(z)
                m_bars.append(m_bar.item())
            z = self.ln(z)
            # LTM read (query = mean pooled z)
            q = z.mean(dim=1)
            o_ltm = self.ltm.read(q)

            # Agent optional tool call
            tool_out = self.agent.execute_step(h_t=z, o_ltm=o_ltm, c_history=torch.zeros_like(q))
            if tool_out:
                yield tool_out
            else:
                logits = self.lm_head(z[:, -1, :])
                token_id = int(torch.argmax(logits, dim=-1).item())
                yield f"token_{token_id} "

            # write summary into LTM
            self.ltm.write_compress(q.squeeze(0))

        yield "<END_OF_STREAM>"


def local_demo_loop() -> None:
    """Run the server locally without Ray."""
    server = TitansInferenceServer()
    gens = server.handle_batch([object(), object()])  # type: ignore
    # If Ray Serve is not present, handle_batch is a normal function (not coroutine); otherwise it's async.
    if hasattr(gens, "__await__"):
        # If Ray Serve present, we can't run here easily; skip.
        print("[local_demo] Ray present; skip local run.")
        return
    for i, gen in enumerate(gens):
        print(f"[stream {i}] ", end="", flush=True)
        for chunk in gen:
            print(chunk, end="", flush=True)
        print()
