
"""
Module 2: Long-Term Memory (LTM) Client

Defines:
- LTMVectorDB Protocol (contract for an external vector database)
- InMemoryVectorDB (a minimal, numpy-based ANN-like demo DB)
- HybridMemoryClient (read/write interface used by the model)

This keeps a *clean interface* for plugging in Milvus/Pinecone/FAISS later.
"""

from __future__ import annotations

from typing import Protocol, List, Tuple, Dict, Any
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class LTMVectorDB(Protocol):
    """Strict contract for the external Vector Database."""
    def ann_search(self, query: np.ndarray, top_k: int, temperature: float) -> List[Tuple[np.ndarray, np.ndarray]]: ...
    def upsert_batch(self, keys: List[np.ndarray], values: List[np.ndarray], weights: List[float], gamma: float) -> None: ...
    def compress_and_prune(self, top_k_retain: int) -> None: ...


class InMemoryVectorDB:
    """A simple in-memory vector DB for demos/tests. Not optimized, but avoids extra deps.
    Stores (key, value, weight). 'weight' is decayed by gamma on upsert for aging."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.keys: List[np.ndarray] = []
        self.values: List[np.ndarray] = []
        self.weights: List[float] = []

    def ann_search(self, query: np.ndarray, top_k: int = 64, temperature: float = 1.0) -> List[Tuple[np.ndarray, np.ndarray]]:
        if len(self.keys) == 0:
            return []
        # Cosine similarity
        q = query.astype(np.float32)
        K = np.stack(self.keys, axis=0).astype(np.float32)  # [N, D]
        V = np.stack(self.values, axis=0).astype(np.float32)

        # Normalize for cosine similarity
        qn = q / (np.linalg.norm(q) + 1e-9)
        Kn = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-9)
        sims = (Kn @ qn)  # [N]

        # Softmax with temperature
        logits = sims / max(temperature, 1e-6)
        probs = np.exp(logits - logits.max())
        probs = probs / (probs.sum() + 1e-9)

        # Top-k indices
        idx = np.argsort(-probs)[: min(top_k, len(probs))]

        return [(K[i], V[i]) for i in idx.tolist()]

    def upsert_batch(self, keys: List[np.ndarray], values: List[np.ndarray], weights: List[float], gamma: float = 0.99) -> None:
        # Age existing weights
        self.weights = [w * gamma for w in self.weights]

        # Insert new items
        for k, v, w in zip(keys, values, weights):
            self.keys.append(np.array(k, dtype=np.float32))
            self.values.append(np.array(v, dtype=np.float32))
            self.weights.append(float(w))

    def compress_and_prune(self, top_k_retain: int) -> None:
        if len(self.keys) <= top_k_retain:
            return
        # Keep top-k by weight
        idx = np.argsort(-np.array(self.weights))[:top_k_retain]
        self.keys = [self.keys[i] for i in idx]
        self.values = [self.values[i] for i in idx]
        self.weights = [self.weights[i] for i in idx]


class HybridMemoryClient(nn.Module):
    """
    The model's client for interacting with the LTM Vector Database.
    """
    def __init__(self, d_model: int, db_client: LTMVectorDB, config: Dict[str, Any]) -> None:
        super().__init__()
        self.vector_db = db_client
        self.gamma = float(config.get("ltm_decay_gamma", 0.99))     # aging
        self.top_k_retention = int(config.get("ltm_top_k", 4096))
        self.read_temp = float(config.get("ltm_read_temp_tau", 1.0))

        # Learned projections for write
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

    @torch.no_grad()
    def read(self, query_vector: Tensor, top_k: int = 64) -> Tensor:
        """Read from LTM via ANN and soft attention fusion."""
        try:
            retrieved = self.vector_db.ann_search(
                query=query_vector.detach().cpu().numpy(),
                top_k=top_k,
                temperature=self.read_temp,
            )
            if not retrieved:
                return torch.zeros_like(query_vector)

            keys = torch.tensor([k for (k, v) in retrieved], device=query_vector.device)
            values = torch.tensor([v for (k, v) in retrieved], device=query_vector.device)

            dots = torch.matmul(query_vector.unsqueeze(0), keys.T)  # [1, K]
            alphas = torch.softmax(dots / max(self.read_temp, 1e-6), dim=-1)
            o_ltm = torch.matmul(alphas, values).squeeze(0)
            return o_ltm
        except Exception:
            return torch.zeros_like(query_vector)

    @torch.no_grad()
    def write_compress(self, pooled_stm: Tensor) -> None:
        """Write new summary; then prune/compact memory externally."""
        k_new = self.w_k(pooled_stm)
        v_new = self.w_v(pooled_stm)
        try:
            self.vector_db.upsert_batch(
                keys=[k_new.detach().cpu().numpy()],
                values=[v_new.detach().cpu().numpy()],
                weights=[1.0],
                gamma=self.gamma,
            )
            self.vector_db.compress_and_prune(self.top_k_retention)
        except Exception as e:
            print(f"[HybridMemoryClient] WARN: write_compress failed: {e}")
