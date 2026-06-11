"""
Titans++ Long-Term Memory driver.

Two backends:
  InMemoryKVStore   — fast, ephemeral (local dev)
  ChromaDBKVStore   — persistent HNSW ANN index (production)

Device safety: all tensor operations keep data on the device
of the incoming query — no silent CPU↔GPU copies.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

import torch
from torch import Tensor

from app.config import settings


# ══════════════════════════════════════════════════════════════════════════════
# In-Memory backend
# ══════════════════════════════════════════════════════════════════════════════

class InMemoryKVStore:
    def __init__(self, d_model: int, capacity: int = 4096, decay: float = 0.99):
        self.d_model  = d_model
        self.capacity = capacity
        self.decay    = decay
        # Start on CPU; migrate lazily to device on first write
        self.keys    = torch.empty(0, d_model)
        self.values  = torch.empty(0, d_model)
        self.weights = torch.empty(0)

    # ── Bug 2 fix: always move store tensors to match the incoming tensor ──────
    def _to(self, device: torch.device):
        self.keys    = self.keys.to(device)
        self.values  = self.values.to(device)
        self.weights = self.weights.to(device)

    def _apply_decay(self):
        if len(self.weights) > 0:
            self.weights = self.weights * self.decay

    def add_entry(self, k: Tensor, v: Tensor):
        self._to(k.device)                            # keep on same device
        self.keys    = torch.cat([self.keys,    k.unsqueeze(0).detach()], dim=0)
        self.values  = torch.cat([self.values,  v.unsqueeze(0).detach()], dim=0)
        self.weights = torch.cat([self.weights, torch.ones(1, device=k.device)], dim=0)

    def top_k_prune(self, k: int):
        if len(self.keys) <= k:
            return
        idx = torch.topk(self.weights, k=k, largest=True).indices
        self.keys    = self.keys[idx]
        self.values  = self.values[idx]
        self.weights = self.weights[idx]

    def compress(self, n_centroids: int = 32):
        if len(self.keys) <= n_centroids:
            return
        with torch.no_grad():
            idx = torch.randint(0, len(self.keys), (n_centroids,), device=self.keys.device)
            centroids = self.keys[idx]
            labels = torch.cdist(self.keys, centroids).argmin(dim=1)
            new_keys, new_vals, new_w = [], [], []
            for c in range(n_centroids):
                mask = labels == c
                if mask.any():
                    new_keys.append(self.keys[mask].mean(0))
                    new_vals.append(self.values[mask].mean(0))
                    new_w.append(self.weights[mask].mean())
            self.keys    = torch.stack(new_keys)
            self.values  = torch.stack(new_vals)
            self.weights = torch.stack(new_w)


# ══════════════════════════════════════════════════════════════════════════════
# ChromaDB backend — persistent HNSW ANN
# ══════════════════════════════════════════════════════════════════════════════

class ChromaDBKVStore:
    LTM_COLLECTION = "titans_ltm"

    def __init__(self, d_model: int, capacity: int = 4096, decay: float = 0.99):
        self.d_model  = d_model
        self.capacity = capacity
        self.decay    = decay
        self._col     = None
        self._size    = 0

    @property
    def keys(self) -> list:
        return [None] * self._size   # only used for len() in metrics

    def _get_col(self):
        if self._col is None:
            import chromadb
            client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
            )
            self._col = client.get_or_create_collection(
                name=self.LTM_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            self._size = self._col.count()
        return self._col

    def _apply_decay_and_prune(self):
        col   = self._get_col()
        count = col.count()
        if count == 0:
            return
        all_items = col.get(include=["metadatas"])
        ids   = all_items["ids"]
        metas = all_items["metadatas"]
        updated = [{**m, "weight": float(m.get("weight", 1.0)) * self.decay} for m in metas]
        col.update(ids=ids, metadatas=updated)
        if count > self.capacity:
            ranked = sorted(zip(ids, updated), key=lambda x: x[1]["weight"])
            col.delete(ids=[r[0] for r in ranked[:count - self.capacity]])
            self._size = self.capacity
        else:
            self._size = count

    def add_entry(self, k: Tensor, v: Tensor):
        col   = self._get_col()
        k_list = k.detach().cpu().float().numpy().tolist()
        v_json = json.dumps(v.detach().cpu().float().numpy().tolist())
        col.upsert(
            ids=[str(uuid.uuid4())],
            embeddings=[k_list],
            documents=[v_json],
            metadatas=[{"weight": 1.0}],
        )
        self._size += 1

    def top_k_prune(self, k: int):
        self._apply_decay_and_prune()

    def compress(self, n_centroids: int = 32):
        pass   # HNSW handles approximate NN natively

    def query_nearest(self, query: Tensor, top_k: int = 32) -> tuple[Tensor, Tensor]:
        """ANN search. Returns (keys, values) on the same device as query."""
        col   = self._get_col()
        count = col.count()
        if count == 0:
            dev = query.device
            return torch.empty(0, self.d_model, device=dev), \
                   torch.empty(0, self.d_model, device=dev)

        n   = min(top_k, count)
        raw = col.query(
            query_embeddings=[query.detach().cpu().float().numpy().tolist()],
            n_results=n,
            include=["embeddings", "documents"],
        )

        dev = query.device
        # Bug 3 fix: explicitly move returned tensors to query's device
        key_vecs = torch.tensor(raw["embeddings"][0], dtype=torch.float32, device=dev)
        val_vecs = torch.stack([
            torch.tensor(json.loads(doc), dtype=torch.float32, device=dev)
            for doc in raw["documents"][0]
        ])
        return key_vecs, val_vecs


# ══════════════════════════════════════════════════════════════════════════════
# Differentiable memory reader — shared by both backends
# ══════════════════════════════════════════════════════════════════════════════

class DifferentiableMemoryReader:
    def __init__(self, d_model: int, temperature: float = 1.0):
        self.d_model     = d_model
        self.temperature = temperature

    def read(self, query: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        if keys.numel() == 0:
            return torch.zeros_like(query)
        # Bug 6 fix: move keys/values to query's device before matmul
        keys   = keys.to(query.device)
        values = values.to(query.device)
        scores  = (query @ keys.T) / (self.temperature * (self.d_model ** 0.5))
        weights = torch.softmax(scores, dim=-1)
        return weights @ values


# ══════════════════════════════════════════════════════════════════════════════
# HybridMemoryClient — unified interface
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class HybridMemoryClient:
    d_model: int
    store:   InMemoryKVStore | ChromaDBKVStore
    reader:  DifferentiableMemoryReader

    def read(self, query: Tensor) -> Tensor:
        if isinstance(self.store, ChromaDBKVStore):
            keys, values = self.store.query_nearest(query.mean(0, keepdim=True))
        else:
            # InMemoryKVStore: migrate to query device
            self.store._to(query.device)
            keys, values = self.store.keys, self.store.values
        return self.reader.read(query, keys, values)

    def write(self, k_new: Tensor, v_new: Tensor):
        if hasattr(self.store, "_apply_decay"):
            self.store._apply_decay()
        for i in range(k_new.size(0)):
            self.store.add_entry(k_new[i], v_new[i])
        self.store.top_k_prune(k=self.store.capacity)
        if hasattr(self.store, "compress"):
            self.store.compress(n_centroids=32)


# ══════════════════════════════════════════════════════════════════════════════
# Factory functions
# ══════════════════════════════════════════════════════════════════════════════

def get_ltm_client(d_model: int) -> HybridMemoryClient:
    store  = InMemoryKVStore(d_model=d_model, capacity=4096, decay=0.99)
    reader = DifferentiableMemoryReader(d_model=d_model)
    return HybridMemoryClient(d_model=d_model, store=store, reader=reader)


def get_ltm_client_chroma(d_model: int) -> HybridMemoryClient:
    """Persistent LTM via ChromaDB HNSW. Falls back to in-memory on error."""
    try:
        store = ChromaDBKVStore(d_model=d_model, capacity=4096, decay=0.99)
        store._get_col()   # test connection eagerly
        reader = DifferentiableMemoryReader(d_model=d_model)
        return HybridMemoryClient(d_model=d_model, store=store, reader=reader)
    except Exception:
        return get_ltm_client(d_model)
