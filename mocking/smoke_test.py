
"""
Smoke tests for the Titans++ reference modules.

Run:
    python smoke_test.py

Expected:
- FixedPoint layer exits early within m_max (prints iteration count)
- LTM read/write returns a vector of the correct shape
- Agent orchestrator returns a TOOL_RESULT
- Local inference server sketch prints streaming tokens
"""

import torch
from module_1_core_layers import FixedPointAttentionLayer, DummyTransformerBlock
from module_2_ltm_client import HybridMemoryClient, InMemoryVectorDB
from module_4_agent_orchestrator import AgentOrchestrator, DummyPolicyHead
from module_5_inference_server import local_demo_loop


def test_fixed_point():
    d_model = 32
    block = DummyTransformerBlock(d_model)
    fp = FixedPointAttentionLayer(block, m_max=5, epsilon=1e-3, lambda_=0.6)
    x = torch.randn(2, 4, d_model)
    y, m_bar = fp(x)
    print("[test_fixed_point] m_bar =", float(m_bar.item()), "output shape:", tuple(y.shape))


def test_ltm():
    d_model = 32
    vdb = InMemoryVectorDB(dim=d_model)
    client = HybridMemoryClient(d_model, vdb, {})
    q = torch.randn(d_model)
    out = client.read(q)  # empty -> zeros
    print("[test_ltm] read empty =>", out.norm().item())
    client.write_compress(torch.randn(d_model))
    out2 = client.read(q)
    print("[test_ltm] read after write =>", out2.shape)


def test_agent():
    d_model = 32
    policy = DummyPolicyHead(d_model, 2)
    agent = AgentOrchestrator(policy, ["<NO_TOOL>", "calculator"])
    tool_out = agent.execute_step(torch.randn(1, 2, d_model), torch.randn(d_model), torch.zeros(1, d_model))
    print("[test_agent] tool_out =>", tool_out)


if __name__ == "__main__":
    test_fixed_point()
    test_ltm()
    test_agent()
    print("[local_demo] starting...")
    local_demo_loop()
