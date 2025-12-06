from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F
from typing import List, Tuple
from app.config import settings


class InMemoryKVStore:
    """
    Stores a list of (k, v, w) triplets.
    Keys/values: (N, D)
    Weights:     (N,)
    """

    def __init__(self, d_model: int, capacity: int = 4096, decay: float = 0.99):
        self.d_model = d_model
        self.capacity = capacity
        self.decay = decay
        self.keys = torch.empty(0, d_model)
        self.values = torch.empty(0, d_model)
        self.weights = torch.empty(0)

    def _apply_decay(self):
        if len(self.weights) > 0:
            self.weights = self.weights * self.decay

    def add_entry(self, k_new: Tensor, v_new: Tensor):
        """
        k_new: (D,)
        v_new: (D,)
        """
        self.keys = torch.cat([self.keys, k_new.unsqueeze(0)], dim=0)
        self.values = torch.cat([self.values, v_new.unsqueeze(0)], dim=0)
        self.weights = torch.cat([self.weights, torch.ones(1)], dim=0)

    def top_k_prune(self, k: int):
        if len(self.keys) <= k:
            return
        idx = torch.topk(self.weights, k=k, largest=True).indices
        self.keys = self.keys[idx]
        self.values = self.values[idx]
        self.weights = self.weights[idx]

    def compress(self, n_centroids: int = 32):
        """
        Very small k-means-like mini-batch compression to reduce memory.
        """
        if len(self.keys) <= n_centroids:
            return

        with torch.no_grad():
            idx = torch.randint(0, len(self.keys), (n_centroids,))
            centroids = self.keys[idx]

            # Assign each key to nearest centroid
            dist = torch.cdist(self.keys, centroids)
            labels = dist.argmin(dim=1)

            new_keys = []
            new_vals = []
            new_w = []

            for c in range(n_centroids):
                mask = (labels == c)
                if mask.any():
                    new_keys.append(self.keys[mask].mean(dim=0))
                    new_vals.append(self.values[mask].mean(dim=0))
                    new_w.append(self.weights[mask].mean())

            self.keys = torch.stack(new_keys)
            self.values = torch.stack(new_vals)
            self.weights = torch.stack(new_w)


class DifferentiableMemoryReader:
    """
    Implements attention-based read:
        α_i(q) = softmax( q·k_i / sqrt(D) )
        o = Σ α_i v_i
    """

    def __init__(self, d_model: int, temperature: float = 1.0):
        self.d_model = d_model
        self.temperature = temperature

    def read(self, query: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        """
        query:  (B, D)
        keys:   (N, D)
        values: (N, D)
        """
        if len(keys) == 0:
            return torch.zeros_like(query)

        scores = (query @ keys.T) / (self.temperature * (self.d_model ** 0.5))  # (B,N)
        weights = torch.softmax(scores, dim=-1)  # (B,N)
        out = weights @ values
        return out


@dataclass
class HybridMemoryClient:
    """
    Full Titans++ Long-Term Memory:
      - decay
      - write (projected STM summary)
      - read (attention)
      - memory pruning
      - compression
    """
    d_model: int
    store: InMemoryKVStore
    reader: DifferentiableMemoryReader

    def read(self, query: Tensor) -> Tensor:
        """
        query: (B, D)
        """
        return self.reader.read(query, self.store.keys, self.store.values)

    def write(self, k_new: Tensor, v_new: Tensor):
        """
        k_new: (B,D)
        v_new: (B,D)
        Writes each batch entry.
        """
        self.store._apply_decay()

        for i in range(k_new.size(0)):
            self.store.add_entry(k_new[i], v_new[i])

        # Maintain memory size
        self.store.top_k_prune(k=self.store.capacity)
        self.store.compress(n_centroids=32)


def get_ltm_client(d_model: int) -> HybridMemoryClient:
    """
    Milvus backend can be added for ANN, but this returns
    a full differentiable LTM implementation (In-Memory).
    """
    store = InMemoryKVStore(d_model=d_model, capacity=4096, decay=0.99)
    reader = DifferentiableMemoryReader(d_model=d_model, temperature=1.0)
    return HybridMemoryClient(d_model=d_model, store=store, reader=reader)
