"""
RAGRetriever — queries ChromaDB and formats results for injection into Titans++.

Query types:
  - Text query  → embed via CLIP text encoder → cosine search
  - Image query → embed via CLIP image encoder → cosine search (cross-modal!)
  - Filtered    → restrict to specific modalities

Results are formatted as structured tokens injected via the tool system:
  <tool:retriever> query → [doc1 | doc2 | ...] </tool>
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.rag.embedder import embed_query, embed_image
from app.config import settings

COLLECTION_NAME = "titans_knowledge_base"


@dataclass
class RAGResult:
    content: str          # text / caption / transcript
    modality: str         # "text" | "image" | "audio"
    source: str           # file path or label
    score: float          # cosine similarity (0–1, higher = more relevant)
    doc_id: str

    def to_token(self) -> str:
        icon = {"text": "📄", "image": "🖼", "audio": "🔊"}.get(self.modality, "•")
        return f"{icon}[{self.modality}|{self.score:.2f}] {self.content[:200]}"


class RAGRetriever:
    """
    Thread-safe retriever.  Lazily connects to ChromaDB on first use.
    Degrades gracefully (returns empty list) when ChromaDB is unavailable.
    """

    def __init__(self):
        self._col = None

    def _get_collection(self):
        if self._col is None:
            try:
                import chromadb
                client = chromadb.HttpClient(
                    host=settings.chroma_host,
                    port=settings.chroma_port,
                )
                self._col = client.get_or_create_collection(
                    name=COLLECTION_NAME,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                return None
        return self._col

    def search(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[list[str]] = None,
    ) -> list[RAGResult]:
        """
        Text query → top-k results across all modalities (or filtered).
        Cross-modal: a text query CAN retrieve images because both live in CLIP space.
        """
        col = self._get_collection()
        if col is None:
            return []

        try:
            q_emb = embed_query(query).tolist()
            where = {"modality": {"$in": modalities}} if modalities else None

            kwargs: dict = dict(
                query_embeddings=[q_emb],
                n_results=min(top_k, max(col.count(), 1)),
                include=["documents", "metadatas", "distances"],
            )
            if where:
                kwargs["where"] = where

            raw = col.query(**kwargs)
            return self._parse(raw)

        except Exception:
            return []

    def search_by_image(
        self,
        image_source: str | bytes,
        top_k: int = 5,
    ) -> list[RAGResult]:
        """
        Image query → retrieve semantically similar content (text or other images).
        Useful for: "find papers that discuss this diagram".
        """
        col = self._get_collection()
        if col is None:
            return []

        try:
            q_emb = embed_image(image_source).tolist()
            raw = col.query(
                query_embeddings=[q_emb],
                n_results=min(top_k, max(col.count(), 1)),
                include=["documents", "metadatas", "distances"],
            )
            return self._parse(raw)
        except Exception:
            return []

    @staticmethod
    def _parse(raw: dict) -> list[RAGResult]:
        results = []
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        ids = raw.get("ids", [[]])[0]

        for doc, meta, dist, doc_id in zip(docs, metas, dists, ids):
            # ChromaDB cosine distance ∈ [0,2]; similarity = 1 - dist/2
            score = round(1.0 - dist / 2.0, 4)
            results.append(RAGResult(
                content=doc or "",
                modality=meta.get("modality", "text"),
                source=meta.get("source", ""),
                score=score,
                doc_id=doc_id,
            ))

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def format_for_injection(self, results: list[RAGResult]) -> str:
        """Format results as a structured token string for the LM context."""
        if not results:
            return "[retriever: no relevant documents found]"
        parts = " | ".join(r.to_token() for r in results)
        return f"[retrieved {len(results)} docs: {parts}]"


# ── Module-level singleton ─────────────────────────────────────────────────────
_retriever: RAGRetriever | None = None


def get_retriever() -> RAGRetriever:
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
    return _retriever
